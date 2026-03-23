import logging
import time
import uuid
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional, List, Union

from sqlalchemy.orm import Session
from fastapi import HTTPException

from src.shared import schemas
from src.db_service import crud, models
from src.shared.config import settings
from src.shared.monitoring import monitoring
from src.rag_service.infrastructure.mistral import call_mistral_chat
from src.rag_service.infrastructure.prompt_templates import (
    detect_template_from_question,
    build_prompt_from_template,
    get_rag_template_ids_note
)
from src.followup_service.infrastructure.history_repository import HistoryRepository
from src.rag_service.domain.intent_classifier import IntentClassifier

logger = logging.getLogger("fintax")

# Context limits (enterprise-safe defaults)
MAX_CONTEXT_CHARS = 5000
MAX_CHUNKS_FOR_CONTEXT = 5
MAX_CHUNK_CHARS = 1000


def _detect_category_safe(question: str) -> str:
    """
    Detect category for the question. Uses category_service if available;
    otherwise falls back to inline keyword rules so DB never gets GENERAL by mistake.
    """
    try:
        from src.category_service.application.category_service import detect_category
        return detect_category(question)
    except Exception as e:
        logger.warning("Category service unavailable, using inline detection: %s", e)
    q = (question or "").lower()
    if "gst" in q:
        return "GST"
    if ("income tax" in q) or ("itr" in q) or ("tax rebate" in q):
        return "INCOME_TAX"
    if "tds" in q:
        return "TDS"
    if ("roc" in q) or ("company filing" in q) or ("roc annual filing" in q):
        return "ROC"
    return "GENERAL"


def _is_truncation_suspected(text: str) -> bool:
    """
    Heuristic detection for truncated LLM responses.
    Flags very short answers or those ending mid-phrase.
    """
    if not text:
        return False
    stripped = text.strip()
    
    # Do not treat explicit knowledge base rejections as truncations
    if "The provided knowledge base does not contain the answer" in stripped:
        return False
        
    if stripped.endswith("Applies") or stripped.endswith("|"):
        return True
    if len(stripped.split()) < 50:
        return True
    return False


def clean_markdown_formatting(text: str) -> str:
    """Removes basic markdown formatting for a cleaner response."""
    if not text: return ""
    return text.replace("**", "").replace("__", "").strip()


def highlight_answer_with_keywords(text: str, keywords: list) -> str:
    """Simple highlighter for keywords (can be expanded for UI)."""
    # Just a placeholder to prevent NameError, returns text as is for now
    return text


def is_high_quality_content(text: str) -> bool:
    """Filters out noisy, low-quality, or meta-data heavy chunks."""
    if not text: return False
    text_lower = text.lower()

    return (
        len(text) > 100 and                     # avoid very short noise
        not text.isupper() and                 # avoid OCR blocks
        "form gst" not in text_lower and       # remove form-related text
        "section" not in text_lower and        # avoid raw legal clauses
        "preface" not in text_lower and        # avoid book metadata
        any(keyword in text_lower for keyword in ["gst", "tax", "bhaaskar"])
    )


def score_document(text: str) -> int:
    """Prioritizes chunks that explain concepts or provide definitions."""
    if not text: return 0
    text_lower = text.lower()

    score = 0
    if "gst is" in text_lower:
        score += 5
    if "definition" in text_lower:
        score += 3
    if "means" in text_lower:
        score += 2
    if "who is" in text_lower:
        score += 3
        
    return score
def extract_search_terms(query: str) -> list:
    """Extracts meaningful search terms by stripping common stop words."""
    stop_words = {
        "who", "is", "what", "define", "explain",
        "tell", "me", "about", "the", "a", "an"
    }
    words = query.lower().split()
    return [w for w in words if w not in stop_words]


class ChatService:
    def __init__(self, db: Session, embedding_model=None):
        self.db = db
        self.embedding_model = embedding_model

    async def process_chat(
        self,
        payload: schemas.QueryCreate,
        reranking_enabled: bool = True,
        reranker_type: Optional[str] = None,
        limit: int = 5,
        hybrid_retrieval_enabled: bool = True,
        query_expansion_enabled: bool = True,
        expansion_strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrates the RAG pipeline:
        1. Query Expansion
        2. Retrieval (Hybrid/Dense)
        3. Reranking
        4. Context Building
        5. LLM Generation
        6. Response Saving
        """
        start_time = time.time()
        question = payload.get_question_text()
        
        if not question:
            raise HTTPException(status_code=400, detail="Missing question text")

        # 1. Session Setup - Ensure session exists with correct user_id
        self._ensure_session(payload)

        # 2. First message: create history entry (title + first_question in chat_sessions.history)
        # Do not generate history/title for temporary chats
        if not payload.is_temporary:
            self.store_first_message(payload.session_id, question)

        
        # 2. Extract History for Rewriter
        chat_history_list = HistoryRepository.get_history_list(self.db, payload.session_id, limit=5)
        chat_history_text = HistoryRepository.get_history_text(self.db, payload.session_id, limit=5)

        # 2a. Modular Query Processing (MANDATORY)
        intent = IntentClassifier.classify(question)
        
        # Resolve last query from history
        last_query = chat_history_list[-1]["content"] if chat_history_list else None

        # Deterministic Query Rewriting
        def rewrite_query(query: str, intent: str, last_query: str = None) -> str:
            if intent == "FOLLOW_UP" and last_query:
                return last_query
            return query
            
        rewritten_question = rewrite_query(question, intent, last_query)
        retrieval_query = rewritten_question
        
        # 3. Category Detection
        payload.category = _detect_category_safe(question)

        # Structured query_metadata (no new tables)
        payload.query_metadata = {
            "language": (payload.language or "english").strip() or "english",
            "category": payload.category or "GENERAL",
            "query_length": len(question or ""),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        query_row = crud.create_query(self.db, payload)
        self._track_session(payload.session_id)

        # Initialise containers
        chunks: List[Dict[str, Any]] = []
        important_words: List[str] = []
        answer_data: Optional[Dict[str, Any]] = None
        
        try:
            # 4. Query Expansion (using rewritten question)
            expanded_query, important_words = self._expand_query(
                rewritten_question,
                query_expansion_enabled,
                expansion_strategy,
            )

            # 5. Retrieval (using optimized retrieval query)
            chunks = await self._retrieve_documents(
                question,  # Original
                retrieval_query, # Rewritten
                limit,
                reranking_enabled,
                hybrid_retrieval_enabled,
                intent=intent
            )

            # 6. Preparation
            chunks = self._prepare_content(
                chunks,
                retrieval_query,
                limit,
                reranking_enabled,
                reranker_type,
            )

            # 7. Context Building
            context = self._build_context(chunks)

            # 8. LLM Generation
            answer_data = await self._generate_answer(
                rewritten_question,
                context,
                chunks,
                important_words,
                chat_history=chat_history_text,
                original_query=question,
                llm_category=payload.category
            )

        except Exception as e:
            logger.error(f"RAG failed: {e}", exc_info=True)
            self._record_failure(question, start_time, e, payload.session_id)
            answer_data = {
                "answer": "System temporary issue. Please try again.",
                "usage": {},
                "model": None,
                "tags": [],
                "language_response": {},
            }

        # Final fallback
        if answer_data is None:
            answer_data = {"answer": "System temporary issue. Please try again.", "usage": {}, "model": None, "tags": [], "language_response": {}}

        # 9. Save QueryResponse
        response_row = self._save_response(query_row, answer_data, chunks, start_time, retrieval_method="hybrid" if hybrid_retrieval_enabled else "dense")

        # 10. Create ChatMessage
        chat_message = None
        try:
            chat_message = self._create_chat_message(payload.session_id, query_row.id, response_row.id, answer_data.get("tags"), payload.user_id)
        except Exception as e:
            logger.warning(f"ChatMessage creation failed: {e}")

        return {
            "answer": answer_data["answer"],
            "reply": answer_data["answer"],
            "important_words": important_words,
            "language_response": answer_data.get("language_response"),
            "tags": answer_data.get("tags", []),
            "query_id": query_row.id,
            "response_id": response_row.id,
            "message_id": chat_message.id if chat_message else None,
            "session_id": payload.session_id,
            "category": payload.category,
        }

    def _ensure_session(self, payload: schemas.QueryCreate):
        """
        Ensure an active session exists for the user.
        Temporary chats and normal chats are handled separately.
        """
        from src.auth_service.application.session_service import (
            get_session_for_user,
            create_new_session,
            create_temporary_session,
        )

        user_id = payload.user_id
        if not user_id:
            raise HTTPException(status_code=401, detail="Missing user_id")

        # ==============================
        # 1️⃣ TEMPORARY CHAT FIRST
        # ==============================
        if payload.is_temporary:

            if payload.session_id:
                existing = crud.get_chat_session_by_session_id(self.db, payload.session_id)
                if existing:
                    payload.session_id = existing.session_id
                    return

            temp_session = create_temporary_session(self.db, user_id)
            payload.session_id = temp_session.session_id
            logger.info(f"Created TEMP session {payload.session_id}")
            return

        # ==============================
        # 2️⃣ NORMAL SESSION CONTINUE
        # ==============================
        if payload.session_id:
            existing = get_session_for_user(self.db, payload.session_id, user_id)
            if existing:
                payload.session_id = existing.session_id
                return

        # ==============================
        # 3️⃣ CREATE NORMAL SESSION
        # ==============================
        new_session = create_new_session(self.db, user_id)
        payload.session_id = new_session.session_id
        logger.info(f"Created normal session {payload.session_id}")

    def _track_session(self, session_id: str):
        if session_id:
            try:
                from src.auth_service.application.session_service import track_session
                track_session(self.db, session_id)
            except Exception as e:
                logger.warning(f"Failed to track session: {e}")

    def _expand_query(self, query: str, enabled: bool, strategy: Optional[str]):
        if not enabled:
            return query, []
        
        try:
            from src.rag_service.application.query_expansion_service import get_expansion_service, parse_strategy
            service = get_expansion_service()
            strat_enum = parse_strategy(strategy or settings.QUERY_EXPANSION_STRATEGY)
            
            result = service.expand(query, strat_enum, max_tokens=200, use_important_words=True)
            
            # Defensive unpacking
            expandeds = result.get("expanded_queries", [query])
            expanded = expandeds[0] if expandeds and isinstance(expandeds[0], str) else query
            words = [w for w in result.get("important_words", []) if isinstance(w, str) and w.strip()]
            
            return expanded, words
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            return query, []

    async def _retrieve_documents(
        self, 
        original_query: str, 
        search_query: str, 
        limit: int, 
        reranking_enabled: bool,
        hybrid_enabled: bool,
        intent: str = "GENERAL"
    ) -> List[Dict]:
        """
        Two-stage retrieval: Strict FTS with ranking first, Vector fallback only if 0 results.
        Uses rule-based term extraction for robust NL search and filtering.
        """
        # 1. Term Extraction Layer
        terms = extract_search_terms(search_query)
        search_term = terms[-1] if terms else search_query
        search_limit = limit * 2 if reranking_enabled else limit

        def _run_fts_search(q_term: str) -> List[Dict]:
            from src.db_service.database import SessionLocal
            from sqlalchemy import text
            db = SessionLocal()
            combined_results = []
            try:
                tables = ["docs_chunks", "book_chunks"]
                for table in tables:
                    try:
                        # Enforce Strict FTS Ranking and is_clean filter using extracted search_term
                        stmt = text(f"""
                            SELECT id, chunk_text as content, chunk_metadata as metadata,
                                   ts_rank(fts_vector, plainto_tsquery('english', :k)) as rank
                            FROM {table}
                            WHERE fts_vector @@ plainto_tsquery('english', :k)
                              AND (is_clean IS TRUE OR is_clean IS NULL)  -- Filter noisy data at source
                            ORDER BY rank DESC
                            LIMIT :limit
                        """)
                        res = db.execute(stmt, {"k": q_term, "limit": search_limit}).fetchall()
                        combined_results.extend([
                            {"id": r.id, "text": r.content, "metadata": r.metadata or {}, "score": float(r.rank)} 
                            for r in res
                        ])
                    except Exception as e:
                        logger.error(f"FTS failed for {table}: {e}")
                return sorted(combined_results, key=lambda x: x["score"], reverse=True)[:search_limit]
            finally:
                db.close()

        def _run_vector_search(query_str: str) -> List[Dict]:
            from src.db_service.database import SessionLocal
            from src.vector_service.infrastructure.vector_search import semantic_search
            db = SessionLocal()
            try:
                if not self.embedding_model: return []
                emb = self.embedding_model.encode(query_str).tolist()
                return semantic_search(db, emb, top_k=search_limit)
            except Exception as e:
                logger.error(f"Vector search failed: {e}")
                return []
            finally:
                db.close()

        # STAGE 1: Strict FTS (using search_term)
        final_chunks = await asyncio.to_thread(_run_fts_search, search_term)
        
        # STAGE 2: Vector Fallback (ONLY if FTS returns 0, using full search_query)
        if not final_chunks:
            final_chunks = await asyncio.to_thread(_run_vector_search, search_query)

        # 1. QUALITY FILTERING & TERM MATCHING
        # Ensure high quality content AND core term presence
        filtered_docs = [
            doc for doc in final_chunks
            if is_high_quality_content(doc.get("text")) and 
               search_term.lower() in (doc.get("text") or "").lower()
        ]
        
        # 2. DEFINITION-ORIENTED RANKING
        filtered_docs = sorted(
            filtered_docs,
            key=lambda d: score_document(d.get("text")),
            reverse=True
        )

        # 3. DEFENSIVE FALLBACK: If filtering is too aggressive, fallback to best quality initial results
        if not filtered_docs:
            filtered_docs = [d for d in final_chunks if is_high_quality_content(d.get("text"))]
            if not filtered_docs:
                filtered_docs = final_chunks[:2]  # Absolute fallback to first 2

        # 4. RERANKING (Optional)
        if reranking_enabled and filtered_docs:
            try:
                from src.rag_service.infrastructure.reranking_service import get_reranking_service
                reranker = get_reranking_service()
                if reranker.is_available():
                    filtered_docs = reranker.rerank(original_query, filtered_docs, top_k=limit)
            except Exception as e:
                logger.error(f"Reranking failed: {e}")

        # 5. LIMIT CONTEXT SIZE (Top 2 for quality)
        final_docs = filtered_docs[:2]

        # 6. MANDATORY RETRIEVAL DEBUG LOGGING
        print(f"[RETRIEVAL DEBUG] BEFORE FILTER: {len(final_chunks)}")
        print(f"[RETRIEVAL DEBUG] AFTER FILTER: {len(final_docs)}")
        print(f"[DEBUG] SEARCH TERMS: {terms}")
        print(f"[DEBUG] FINAL SEARCH TERM: {search_term}")
        
        for doc in final_docs:
            print(f"[FINAL DOC] {doc['text'][:200]}...")

        return final_docs

    def _prepare_content(
        self, 
        chunks: List[Dict], 
        query: str, 
        limit: int, 
        reranking_enabled: bool, 
        reranker_type: Optional[str]
    ) -> List[Dict]:
        
        # 1. Merge/Normalize (Basic check)
        original_chunks = [c for c in chunks if c.get("text") and c.get("text").strip()]
        
        # Reranking is now handled during retrieval for efficiency
        return original_chunks[:limit]

    def _build_context(self, chunks: List[Dict]) -> str:
        if not chunks:
            return "No specific context available."

        context_parts = []
        current_len = 0
        max_chars = MAX_CONTEXT_CHARS

        for idx, c in enumerate(chunks):
            if idx >= MAX_CHUNKS_FOR_CONTEXT:
                break

            text = (c.get("text") or "").strip()
            if not text:
                continue

            if len(text) > MAX_CHUNK_CHARS:
                text = text[:MAX_CHUNK_CHARS]

            meta = c.get("metadata", {}) or {}
            source = meta.get("source", "unknown")

            block = f"[Source: {source}]\n{text}\n\n"
            if current_len + len(block) > max_chars:
                break

            context_parts.append(block)
            current_len += len(block)

        return "".join(context_parts)

    async def _generate_answer(
        self, 
        query: str, 
        context: str, 
        chunks: List[Dict], 
        important_words: List[str],
        chat_history: str = "No previous conversation history.",
        original_query: str = "",
        llm_category: str = "GENERAL"
    ) -> Dict[str, Any]:
        # 1. Hallucination Block for PERSON queries
        titles = ["mr", "mrs", "ms", "dr"]
        words = query.lower().strip().split()
        is_person = any(w.rstrip(".") in titles for w in words) or any(w[0].isupper() for w in query.split()[1:]) if len(query.split()) > 1 else False
        
        if is_person and not context.strip():
            logger.info(f"Blocking hallucination for person query: {query}")
            return {
                "answer": "No relevant information found in the knowledge base regarding this person.",
                "tags": ["no_info"],
                "language_response": {"tamil": "இந்த நபர் பற்றிய தகவல்கள் அறிவுத் தளத்தில் இல்லை."},
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "model": "rule-based-guard"
            }

        # 2. Template
        template_id, params = detect_template_from_question(query)

        # Override for GENERAL category to avoid GST Expert if rewriter says it's generic
        if llm_category == "GENERAL" and template_id == "gst_expert":
            # If the user explicitly mentions GST in their query, we still use GST Expert
            if "gst" not in query.lower() and "gst" not in original_query.lower():
                logger.info(f"Overriding template from {template_id} to rag due to GENERAL category")
                template_id = "rag"

        params.update({
            "retrieved_context": context, 
            "user_query": query,
            "important_words": important_words,
            "chat_history": chat_history,
            "original_query": original_query,
            "rewritten_query": query,
            "retrieved_chunks": context
        })
        
        if template_id == "rag":
            params["template_ids_note"] = get_rag_template_ids_note()
            
        prompt = build_prompt_from_template(template_id, params)
        
        # Call LLM
        answer = ""
        llm_model = settings.MISTRAL_MODEL
        usage = {}
        
        if settings.MISTRAL_ENABLED:
            try:
                response = call_mistral_chat(
                    prompt, 
                    settings.MISTRAL_API_KEY, 
                    llm_model
                )
                raw = response.get("content", "")
                answer = clean_markdown_formatting(raw)
                usage = response.get("usage", {}) or {}
                llm_model = response.get("model", llm_model)  # Update if different

                # Truncation detection + single auto-continue call
                if _is_truncation_suspected(answer):
                    logger.warning("⚠ Possible truncation detected in LLM answer; attempting auto-continue.")
                    try:
                        continue_prompt = f"{prompt}\n\nContinue from where you stopped. Do not repeat."
                        cont_response = call_mistral_chat(
                            continue_prompt,
                            settings.MISTRAL_API_KEY,
                            llm_model,
                        )
                        cont_raw = cont_response.get("content", "")
                        cont_answer = clean_markdown_formatting(cont_raw)
                        if cont_answer:
                            answer = f"{answer.rstrip()}\n\n{cont_answer}"
                            cont_usage = cont_response.get("usage", {}) or {}
                            usage = {
                                "prompt_tokens": (usage.get("prompt_tokens", 0) or 0)
                                + (cont_usage.get("prompt_tokens", 0) or 0),
                                "completion_tokens": (usage.get("completion_tokens", 0) or 0)
                                + (cont_usage.get("completion_tokens", 0) or 0),
                                "total_tokens": (usage.get("total_tokens", 0) or 0)
                                + (cont_usage.get("total_tokens", 0) or 0),
                            }
                    except Exception as cont_e:
                        logger.warning(f"Auto-continue call failed: {cont_e}")
            except Exception as e:
                logger.error(f"LLM failed: {e}")
                answer = f"Based on knowledge base:\n{context[:1000]}"
        else:
             answer = f"Based on knowledge base:\n{context[:1000]}"

        # Highlight
        if important_words:
            try:
                answer = highlight_answer_with_keywords(answer, important_words)
            except: 
                pass
                
        # Auto-tag
        tags = []
        try:
            from src.rag_service.application.tagging_service import tag_response
            tags = tag_response(answer, query)
        except: pass
        
        # Multi-lang
        lang_response = None
        try:
            from src.rag_service.application.multilang_service import build_language_response
            lang_response = build_language_response(answer, include_tamil=True)
        except: pass
        
        return {
            "answer": answer,
            "tags": tags,
            "language_response": lang_response,
            "usage": usage,
            "model": llm_model
        }

    def _save_response(self, query_row, answer_data, chunks, start_time, retrieval_method: str = "dense"):
        usage = answer_data.get("usage", {}) or {}
        latency = int((time.time() - start_time) * 1000)
        retrieved_context_ids = [str(c.get("id")) for c in chunks if c.get("id")]

        # Structured response_metadata for analytics, evaluation, debugging (no new tables)
        response_metadata = {
            "model": answer_data.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "latency_ms": latency,
            "retrieved_chunk_ids": retrieved_context_ids,
            "retrieval_method": retrieval_method,
            "chunks_count": len(retrieved_context_ids),
        }
        # Optional quality metrics: add when available from pipeline
        if answer_data.get("confidence_score") is not None:
            response_metadata["confidence_score"] = answer_data["confidence_score"]
        if answer_data.get("rerank_score") is not None:
            response_metadata["rerank_score"] = answer_data["rerank_score"]
        if answer_data.get("context_relevance") is not None:
            response_metadata["context_relevance"] = answer_data["context_relevance"]

        response_create = schemas.ResponseCreate(
            query_id=query_row.id,
            response_text=answer_data.get("answer", ""),
            retrieved_context_ids=retrieved_context_ids,
            llm_model=answer_data.get("model"),
            latency_ms=latency,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            tags=answer_data.get("tags", []),
            language_response=answer_data.get("language_response", {}),
            response_metadata=response_metadata,
        )
        return crud.create_response(self.db, response_create)

    def _create_chat_message(self, session_id, query_id, response_id, tags, user_id=None):
        try:
            from src.auth_service.application.session_service import get_or_create_session

            if not user_id:
                logger.warning("Skipping chat message creation: missing user_id")
                return None

            get_or_create_session(self.db, user_id, session_id=session_id)
            msg = schemas.ChatMessageCreate(
                session_id=session_id,
                query_id=query_id,
                response_id=response_id,
                tags=tags,
                react="no_react"
            )
            chat_message = crud.create_chat_message(self.db, msg)
            return chat_message
        except Exception as e:
            logger.warning(f"Failed to create chat message: {e}")
            return None

    def _record_failure(self, query, start_time, error, session_id):
        latency = int((time.time() - start_time) * 1000)
        monitoring.record_request(
            query_text=query,
            latency_ms=latency,
            success=False,
            error=str(error),
            session_id=session_id
        )

    # =============================================================================
    # Edit question & Regenerate answer (Fintax-style; no new tables, update same rows)
    # =============================================================================

    def edit_query(self, query_id: int, new_text: str, user_id: str) -> Optional[models.UserQuery]:
        """
        Update the same user_queries row: set query_text and metadata {"edited": True}.
        Verifies the query's session belongs to user_id. Commits in crud immediately.
        """
        query_row = crud.get_query_by_id(self.db, query_id)
        if not query_row:
            raise HTTPException(status_code=404, detail="Query not found")
        session = crud.get_chat_session_by_session_id(self.db, query_row.session_id or "")
        if not session or session.user_id != user_id:
            raise HTTPException(status_code=403, detail="You can only edit your own messages")
        new_text = (new_text or "").strip()
        if not new_text:
            raise HTTPException(status_code=400, detail="Question text cannot be empty")
        return crud.update_query_text_and_metadata(
            self.db, query_id, new_text, metadata_merge={"edited": True}
        )

    def hide_future_messages(self, session_id: str, query_id: int, user_id: str) -> int:
        """
        Find all chat_messages in session after the message for query_id; set metadata.hidden = true.
        No physical delete; keeps history safe. Verifies session belongs to user. Returns count hidden.
        """
        session = crud.get_chat_session_by_session_id(self.db, session_id)
        if not session or session.user_id != user_id:
            raise HTTPException(status_code=403, detail="You can only edit your own sessions")
        return crud.hide_messages_after_query(self.db, session_id, query_id)

    def get_visible_context(self, session_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        """
        Return conversation for session excluding messages with metadata.hidden = true.
        Use for LLM context and for API so hidden messages are not sent to client.
        """
        return crud.get_session_messages_joined(
            self.db, session_id, limit=limit, exclude_hidden=True
        )

    async def regenerate_response(
        self,
        query_id: int,
        reranking_enabled: bool = True,
        reranker_type: Optional[str] = None,
        limit: int = 5,
        hybrid_retrieval_enabled: bool = True,
        query_expansion_enabled: bool = True,
        expansion_strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch updated query, run retrieval pipeline, generate new answer, update existing
        query_responses row. chat_messages links unchanged. Returns updated answer and metadata.
        """
        query_row = crud.get_query_by_id(self.db, query_id)
        if not query_row:
            raise HTTPException(status_code=404, detail="Query not found")
        response_row = crud.get_response_by_query_id(self.db, query_id)
        if not response_row:
            raise HTTPException(status_code=404, detail="Response not found for this query")
        question = query_row.query_text or ""
        if not question:
            raise HTTPException(status_code=400, detail="Query has no text")
        start_time = time.time()
        try:
            expanded_query, important_words = self._expand_query(
                question, query_expansion_enabled, expansion_strategy
            )
            chunks = await self._retrieve_documents(
                question, expanded_query, limit, reranking_enabled, hybrid_retrieval_enabled
            )
            chunks = self._prepare_content(
                chunks, question, limit, reranking_enabled, reranker_type
            )
            context = self._build_context(chunks)
            history_text = HistoryRepository.get_history_text(self.db, query_row.session_id, limit=5)
            answer_data = await self._generate_answer(
                question, context, chunks, important_words, history_text
            )
            latency_ms = int((time.time() - start_time) * 1000)
            crud.update_response_content(
                self.db,
                response_id=response_row.id,
                response_text=answer_data["answer"],
                retrieved_context_ids=[c.get("id") for c in chunks if c.get("id")],
                llm_model=answer_data.get("model"),
                latency_ms=latency_ms,
                tags=answer_data.get("tags"),
                language_response=answer_data.get("language_response"),
            )
            return {
                "answer": answer_data["answer"],
                "important_words": important_words,
                "language_response": answer_data.get("language_response"),
                "tags": answer_data.get("tags", []),
                "query_id": query_id,
                "response_id": response_row.id,
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Regenerate failed: {e}", exc_info=True)
            self._record_failure(question, start_time, e, query_row.session_id or "")
            raise HTTPException(status_code=500, detail=str(e))

    # =============================================================================
    # Session & History Service Methods (Fintax-style lifecycle)
    # =============================================================================

    def ensure_session_exists(self, user_id: str):
        """If no active session for user → create one. Delegates to session_service."""
        from src.auth_service.application.session_service import ensure_session_exists as _ensure
        return _ensure(self.db, user_id)

    def store_first_message(self, session_id: str, question: str) -> None:
        """
        If session has no history yet: generate title via LLM and store in chat_sessions.history.
        Structure: {"title": "Short generated title", "first_question": "User first message"}
        """
        if not session_id or not (question or "").strip():
            return
        session = crud.get_chat_session_by_session_id(self.db, session_id)
        if not session:
            return
        existing = (session.history or {}) if isinstance(session.history, dict) else {}
        if existing.get("title"):
            return
        title = self.generate_chat_title(question)
        first_question = (question or "").strip()[:1000]
        crud.update_chat_session_history(
            self.db,
            session_id,
            {"title": title or "New chat", "first_question": first_question},
        )
        logger.info(f"History entry set for session {session_id}: {title}")

    def get_user_history(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Return sessions for user (exclude deleted), sorted latest first.
        Each item: session_id, title, category, updated_at, created_at.
        Title from chat_sessions.history.title.
        Category (session badge) is the dominant category among user_queries in that session,
        with ties broken by the first question's category; GENERAL as final fallback.
        """
        sessions = crud.get_chat_sessions_by_user(self.db, user_id, limit=limit)
        try:
            from src.chat_service.application.session_badge_service import calculate_session_badge
        except Exception:
            calculate_session_badge = None

        out = []
        for s in sessions:
            hist = (s.history or {}) if isinstance(s.history, dict) else {}
            title = hist.get("title") or "New chat"

            # Skip sessions with no title (temporary chats)
            if not title and not calculate_session_badge:
                continue
            
            # If origin/Begam logic was to skip, let's respect that for temporary chats
            if not hist.get("title"):
                continue

            if calculate_session_badge:
                try:
                    category = calculate_session_badge(self.db, s.session_id)
                except Exception:
                    category = "GENERAL"
            else:
                category = "GENERAL"

            out.append({
                "session_id": s.session_id,
                "title": title,
                "category": category,
                "updated_at": s.updated_at.isoformat() if s.updated_at else None,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            })
        return out

    def get_session_messages(self, session_id: str, limit: int = 500) -> List[Dict[str, Any]]:
        """
        Return visible conversation for session (excludes messages with metadata.hidden = true).
        Join user_queries + query_responses, order by time ASC. Hidden messages not sent to frontend.
        """
        return crud.get_session_messages_joined(
            self.db, session_id, limit=limit, exclude_hidden=True
        )

    def update_session_title(self, session_id: str, title: str, user_id: str) -> bool:
        """
        Rename chat title: update chat_sessions.history.title. Verifies session belongs to user.
        Returns True if updated, False if session not found or not owned by user.
        """
        session = crud.get_chat_session_by_session_id(self.db, session_id)
        if not session or session.user_id != user_id:
            return False
        existing = (session.history or {}) if isinstance(session.history, dict) else {}
        updated = {**existing, "title": (title or "").strip()[:200] or "New chat"}
        if "first_question" not in updated and existing.get("first_question"):
            updated["first_question"] = existing["first_question"]
        crud.update_chat_session_history(self.db, session_id, updated)
        return True

    def delete_session(self, session_id: str, user_id: str) -> Union[bool, str]:
        """
        Delete a chat session. Verifies ownership first.
        Returns True on success, "not_found", "not_owned", or False on error.
        """
        session_id = (session_id or "").strip()
        session = crud.get_chat_session_by_session_id(self.db, session_id)
        if not session:
            return "not_found"
        if session.user_id.strip() != user_id.strip():
            logger.warning(f"User {user_id} tried to delete session {session_id} owned by {session.user_id}")
            return "not_owned"
        
        return crud.delete_chat_session(self.db, session_id)

    def generate_chat_title(self, first_question: str) -> Optional[str]:
        """
        Generate a short 4-word title for the chat using LLM.
        Prompt: "Generate a short 4-word title for this chat"
        Returns stripped title or None on failure.
        """
        if not first_question or not first_question.strip():
            return None
        prompt = (
            "Generate a short 4-word title for this chat. "
            "Reply with only the title, no quotes or explanation. "
            f"First question: {first_question.strip()[:500]}"
        )
        try:
            if not settings.MISTRAL_ENABLED or not settings.MISTRAL_API_KEY:
                words = first_question.strip().split()[:4]
                return " ".join(words) or "New chat"
            response = call_mistral_chat(
                prompt,
                settings.MISTRAL_API_KEY,
                settings.MISTRAL_MODEL,
                timeout=15,
            )
            raw = (response.get("content") or "").strip()
            if not raw:
                words = first_question.strip().split()[:4]
                return " ".join(words) or "New chat"
            # Take first line and first 4 words
            first_line = raw.split("\n")[0].strip()
            words = first_line.split()[:4]
            return " ".join(words) if words else "New chat"
        except Exception as e:
            logger.warning(f"Title generation failed: {e}")
            words = first_question.strip().split()[:4]
            return " ".join(words) if words else None

    # =============================================================================
    # Reaction Service Methods (single emoji per message in chat_messages.react)
    # =============================================================================

    def set_message_reaction(self, message_id: int, user_id: str, emoji: str):
        """
        Update chat_messages.react for the message. Only if message belongs to user's session.
        Empty emoji → set to "no_react". Returns updated ChatMessage.
        """
        msg = crud.set_message_reaction(self.db, message_id, user_id, emoji)
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found or not yours")
        return msg

    def get_message_reaction(self, message_id: int) -> str:
        """Return the stored emoji for the message (or "no_react")."""
        return crud.get_message_reaction(self.db, message_id)
