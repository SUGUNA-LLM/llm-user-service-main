import logging
import time
import uuid
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional, List

from sqlalchemy.orm import Session
from fastapi import HTTPException

from src.shared import schemas
from src.db_service import crud, models
from src.shared.config import settings
from src.shared.monitoring import monitoring
from src.rag_service.infrastructure.mistral import call_mistral_chat
from src.rag_service.infrastructure.llm_service import clean_markdown_formatting, highlight_answer_with_keywords
from src.subscription_service.application.token_limit_service import (
    calculate_dynamic_max_output,
    handle_finish_reason,
    validate_input_tokens,
)

from src.rag_service.infrastructure.prompt_templates import (
    detect_template_from_question,
    build_prompt_from_template,
    get_rag_template_ids_note
)
logger = logging.getLogger("fintax")

def debug_log(msg):
    logger.info(msg)
    print(msg, flush=True)  # fallback print

# Context limits (defaults; may be overridden per tier at runtime)
DEFAULT_MAX_CONTEXT_CHARS = 5000
DEFAULT_MAX_CHUNKS_FOR_CONTEXT = 5
DEFAULT_MAX_CHUNK_CHARS = 1000


def _detect_category_safe(question: str) -> str:
    """
    Detect category for the question. Uses category_service if available;
    otherwise falls back to inline keyword rules so DB never gets GENERAL by mistake.
    """
    try:
        from src.category_service.application.category_service import detect_category
        return detect_category(question)
    except Exception as e:
        logger.warning(f"⚠ Error: {e}", exc_info=True)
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
    if stripped.endswith("Applies") or stripped.endswith("|"):
        return True
    if len(stripped.split()) < 50:
        return True
    return False

class ChatService:
    def __init__(
        self,
        db: Session,
        embedding_model=None,
        tier_config: Optional[Dict[str, Any]] = None,
        subscription_plan: Optional[str] = None,
    ):
        self.db = db
        self.embedding_model = embedding_model
        self.tier_config = tier_config or {}
        self.subscription_plan = (subscription_plan or "free").strip().lower()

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
        debug_log("🔥 PROCESS_CHAT STARTED")
        start_time = time.time()
        question = payload.get_question_text()
        debug_log(f"📩 Question: {question}")

        if not question or not isinstance(question, str):
            debug_log(f"❌ Invalid question: {question}")
            raise HTTPException(status_code=400, detail="Invalid question")
        llm_question_override = None
        if isinstance(payload.query_metadata, dict):
            llm_question_override = payload.query_metadata.get("llm_question_override")
        if isinstance(llm_question_override, str) and llm_question_override.strip():
            question = llm_question_override.strip()
        
        if not question:
            raise HTTPException(status_code=400, detail="Missing question text")

        # 1. Session Setup - Ensure session exists with correct user_id
        self._ensure_session(payload)
        debug_log("STEP 1: Session ready")

        # 2. First message: create history entry (title + first_question in chat_sessions.history)
        # Do not generate history/title for temporary chats
        if not payload.is_temporary:
            self.store_first_message(payload.session_id, question)

        
        # 2b. Follow-up interception processing
        try:
            from src.followup_service.application.followup_pipeline import FollowupPipeline
            rewritten, is_followup = FollowupPipeline.process(
                self.db,
                payload.session_id,
                question,
                plan_type=self.subscription_plan,
            )
            if is_followup and rewritten and rewritten != question:
                logger.info(f"Follow-up rewritten: '{question}' -> '{rewritten}'")
                # Note: We update `question` variable used for RAG downstream context.
                # However we want the original query to be the one we track in db for display.
                question = rewritten
        except Exception as e:
            logger.warning(f"Follow-up rewriting failed: {e}", exc_info=True)

        # 2c. Enterprise input hygiene: strip risky markdown/symbols and cap query length (tokenizer)
        from src.utils.tokenizer_service import sanitize_user_query

        question = sanitize_user_query(question)
        if not question:
            raise HTTPException(status_code=400, detail="Invalid question")

        # 3. Category Detection (MUST run before retrieval) + Save Initial Query
        payload.category = _detect_category_safe(question)

        # Structured query_metadata for analytics, evaluation, debugging (no new tables)
        existing_metadata = payload.query_metadata if isinstance(payload.query_metadata, dict) else {}
        payload.query_metadata = {
            "language": (payload.language or "english").strip() or "english",
            "category": payload.category or "GENERAL",
            "query_length": len(question or ""),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            **existing_metadata,
        }
        
        # ── 🔥 FIRE EXTENDED TOKENIZER HOOK (PRINTS TO TERMINAL) ──────────
        # 🔥 TOKENIZER FIXED BLOCK
        try:
            debug_log("🚀 TOKENIZER START")
        
            from src.utils.tokenizer_service import get_token_details
        
            token_data = get_token_details(question)
        
            debug_log(f"✅ Token Count: {token_data.get('count')}")
        
        except Exception as e:
            logger.error(f"❌ TOKENIZER ERROR: {e}", exc_info=True)
        # ──────────────────────────────────────────────────────────────────

        query_row = crud.create_query(self.db, payload)
        self._track_session(payload.session_id)

        # Initialise containers so we can always attempt to save a response row
        chunks: List[Dict[str, Any]] = []
        important_words: List[str] = []
        answer_data: Optional[Dict[str, Any]] = None

        try:
            debug_log("STEP 2: Query expansion")
            # 3. Query Expansion
            expanded_query, important_words = self._expand_query(
                question,
                query_expansion_enabled,
                expansion_strategy,
            )

            debug_log("STEP 3: Retrieval")
            # 4. Retrieval
            chunks = await self._retrieve_documents(
                question,
                expanded_query,
                limit,
                reranking_enabled,
                hybrid_retrieval_enabled,
            )

            # 5. Reranking & Preparation
            chunks = self._prepare_content(
                chunks,
                question,
                limit,
                reranking_enabled,
                reranker_type,
            )

            debug_log("STEP 4: Context build")
            # 6. Context Building
            context = self._build_context(chunks)

            # 6b. Tax / GST web search (Serper) — augments context when trigger rules match
            context, web_response = await self._maybe_augment_context_with_web(
                question, payload.category or "GENERAL", context
            )

            debug_log("STEP 5: LLM generation")
            # 7. LLM Generation
            answer_data = await self._generate_answer(
                question,
                context,
                chunks,
                important_words,
            )
            answer_data["web_search_used"] = web_response.search_used
            answer_data["web_sources"] = [
                {"title": r.title, "url": r.url} for r in web_response.results
            ]
            answer_data["web_search_reason"] = web_response.reason

        except Exception as e:
            logger.error(f"🔥 RAG FAILED: {e}", exc_info=True)

            import traceback
            traceback.print_exc()

            self._record_failure(question, start_time, e, payload.session_id)

            answer_data = {
                "answer": f"❌ Internal error: {str(e)}",
                "usage": {},
                "model": None,
                "tags": [],
                "language_response": {},
                "web_search_used": False,
                "web_sources": [],
                "web_search_reason": None,
            }

        # Absolute fallback: never proceed with answer_data=None
        if answer_data is None:
            answer_data = {
                "answer": "System temporary issue. Please try again.",
                "usage": {},
                "model": None,
                "tags": [],
                "language_response": {},
                "web_search_used": False,
                "web_sources": [],
                "web_search_reason": None,
            }

        # 8. Save QueryResponse (commit in crud, service layer) with full response_metadata
        response_row = self._save_response(
            query_row,
            answer_data,
            chunks,
            start_time,
            retrieval_method="hybrid" if hybrid_retrieval_enabled else "dense",
        )

        # 9. Create ChatMessage linking query_id and response_id
        chat_message = None
        try:
            chat_message = self._create_chat_message(
                payload.session_id,
                query_row.id,
                response_row.id,
                answer_data.get("tags"),
                payload.user_id,  # Pass actual user_id
            )
        except Exception as e:
            # ChatMessage creation failure should not break the main chat flow
            logger.warning(f"ChatMessage creation failed: {e}", exc_info=True)

        usage = (answer_data.get("usage") or {}) if isinstance(answer_data, dict) else {}
        total_tokens = int(usage.get("total_tokens") or 0) if isinstance(usage, dict) else 0
        prompt_tokens = int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
        completion_tokens = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0

        return {
            "answer": answer_data["answer"],
            "reply": answer_data["answer"],  # Frontend compatibility
            "important_words": important_words,
            "language_response": answer_data.get("language_response"),
            "tags": answer_data.get("tags", []),
            "query_id": query_row.id,
            "response_id": response_row.id,
            "message_id": chat_message.id if chat_message else None,
            "session_id": payload.session_id,
            # Return the detected category so UI can show correct badge immediately
            "category": payload.category,
            # Subscription usage tracking (used by API layer for atomic counters)
            "tokens_used": total_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "finish_reason": answer_data.get("finish_reason"),
            "max_tokens_used": answer_data.get("max_tokens_used"),
            "plan_output_cap": answer_data.get("plan_output_cap"),
            "max_output_used": answer_data.get("max_output_used"),
            "plan_max_output": answer_data.get("plan_max_output"),
            "dynamic_output_reason": answer_data.get("dynamic_output_reason"),
            "calc_reason": answer_data.get("calc_reason"),
            "actual_input_tokens": answer_data.get("actual_input_tokens"),
            "actual_input": answer_data.get("actual_input"),
            "max_output_tokens": answer_data.get("max_output_tokens"),
            "was_truncated": answer_data.get("was_truncated"),
            "web_search_used": answer_data.get("web_search_used", False),
            "web_sources": answer_data.get("web_sources") or [],
            "web_search_reason": answer_data.get("web_search_reason"),
        }

    async def _maybe_augment_context_with_web(
        self, question: str, category: str, context: str
    ):
        """Run tax-only web search when rules allow; append excerpt block to KB context."""
        from src.web_search_service.application.search_service import (
            format_web_results_for_prompt,
            search_tax_web,
        )

        web_response = await search_tax_web(
            question=question,
            category=category or "GENERAL",
            max_results=3,
        )
        if web_response.search_used:
            extra = format_web_results_for_prompt(web_response)
            if extra:
                context = context + extra
            logger.info(
                "Web search used | query=%s sources=%d tokens_added=%d",
                web_response.query,
                len(web_response.results),
                web_response.search_tokens,
            )
        else:
            logger.debug("Web search skipped | reason=%s", web_response.reason)
        return context, web_response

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
                logger.warning(f"⚠ Error: {e}", exc_info=True)

    def _expand_query(self, query: str, enabled: bool, strategy: Optional[str]):
        if not enabled:
            return query, []
        
        try:
            from src.rag_service.application.query_expansion_service import get_expansion_service, parse_strategy
            service = get_expansion_service()
            strat_enum = parse_strategy(strategy or settings.QUERY_EXPANSION_STRATEGY)
            
            p = (self.subscription_plan or "free").strip().lower()
            # Per-plan helper caps (never allow expansion to use 8192).
            exp_cap = 200 if p == "free" else 300 if p == "pro" else 400 if p == "enterprise" else 200
            result = service.expand(
                query,
                strat_enum,
                max_tokens=exp_cap,
                use_important_words=True,
                plan_type=p,
            )
            
            # Defensive unpacking
            expandeds = result.get("expanded_queries", [query])
            expanded = expandeds[0] if expandeds and isinstance(expandeds[0], str) else query
            words = [w for w in result.get("important_words", []) if isinstance(w, str) and w.strip()]
            
            return expanded, words
        except Exception as e:
            logger.warning(f"⚠ Error: {e}", exc_info=True)
            return query, []

    async def _retrieve_documents(
        self, 
        original_query: str, 
        search_query: str, 
        limit: int, 
        reranking_enabled: bool,
        hybrid_enabled: bool
    ) -> List[Dict]:
        
        # Embedding
        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized in ChatService")
        
        try:
            query_embedding = await asyncio.to_thread(self.embedding_model.encode, search_query)
            query_embedding = query_embedding.tolist()
        except Exception as e:
            raise RuntimeError(f"Embedding failed: {e}")

        search_limit = limit * 2 if reranking_enabled else limit

        def _run_vector_search_sync():
            """Run sync vector search in thread so event loop is not blocked (Option B)."""
            from src.db_service.database import SessionLocal
            from src.vector_service.infrastructure.vector_search import semantic_search as sync_semantic_search
            db = SessionLocal()
            try:
                if hybrid_enabled:
                    from src.vector_service.infrastructure.hybrid_retrieval import hybrid_retrieve
                    from src.vector_service.infrastructure.search_service import get_search_service
                    sparse = get_search_service().get_retriever()
                    results = hybrid_retrieve(
                        db, search_query, query_embedding, sparse, k=search_limit
                    )
                    return [
                        {
                            "id": r.get("doc", {}).get("id"),
                            "text": r.get("doc", {}).get("content", ""),
                            "metadata": r.get("doc", {}).get("metadata", {}),
                            "score": r.get("score", 0.0),
                        }
                        for r in results
                    ]
                return sync_semantic_search(db, query_embedding, top_k=search_limit)
            finally:
                db.close()

        try:
            return await asyncio.to_thread(_run_vector_search_sync)
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            if hybrid_enabled:
                def _fallback_dense_sync():
                    from src.db_service.database import SessionLocal
                    from src.vector_service.infrastructure.vector_search import semantic_search as sync_semantic_search
                    db = SessionLocal()
                    try:
                        return sync_semantic_search(db, query_embedding, top_k=search_limit)
                    finally:
                        db.close()
                return await asyncio.to_thread(_fallback_dense_sync)
            raise e

    def _prepare_content(
        self, 
        chunks: List[Dict], 
        query: str, 
        limit: int, 
        reranking_enabled: bool, 
        reranker_type: Optional[str]
    ) -> List[Dict]:
        
        # 1. Merge/Normalize (Basic check)
        valid_chunks = [c for c in chunks if c.get("text") and c.get("text").strip()]
        
        # 2. Rerank
        if reranking_enabled and valid_chunks:
            try:
                from src.rag_service.infrastructure.reranking_service import get_reranking_service, RerankerType
                service = get_reranking_service()
                
                # Determine type
                r_type = None
                if reranker_type:
                    try:
                        r_type = RerankerType(reranker_type.lower())
                    except Exception as e:
                        logger.warning(f"⚠ Error: {e}", exc_info=True)
                
                # Align with retrieval: search_limit = limit * 2 when reranking is on
                initial_limit = min(len(valid_chunks), max(limit * 2, 20))
                valid_chunks = service.rerank(
                    query,
                    valid_chunks,
                    top_k=limit,
                    initial_limit=initial_limit,
                    reranker_type=r_type,
                )
            except Exception as e:
                logger.warning(f"⚠ Error: {e}", exc_info=True)
                valid_chunks = valid_chunks[:limit]
        else:
            valid_chunks = valid_chunks[:limit]
            
        return valid_chunks

    def _build_context(self, chunks: List[Dict]) -> str:
        if not chunks:
            return "No specific context available."

        context_parts = []
        current_len = 0
        max_chars = int(self.tier_config.get("max_context_chars") or DEFAULT_MAX_CONTEXT_CHARS)
        max_chunks_for_context = int(self.tier_config.get("max_chunks") or DEFAULT_MAX_CHUNKS_FOR_CONTEXT)
        max_chunk_chars = int(self.tier_config.get("max_chunk_chars") or DEFAULT_MAX_CHUNK_CHARS)
        if max_chars <= 0:
            max_chars = DEFAULT_MAX_CONTEXT_CHARS
        if max_chunks_for_context <= 0:
            max_chunks_for_context = DEFAULT_MAX_CHUNKS_FOR_CONTEXT
        if max_chunk_chars <= 0:
            max_chunk_chars = DEFAULT_MAX_CHUNK_CHARS

        for idx, c in enumerate(chunks):
            if idx >= max_chunks_for_context:
                break

            text = (c.get("text") or "").strip()
            if not text:
                continue

            if len(text) > max_chunk_chars:
                text = text[:max_chunk_chars]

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
        important_words: List[str]
    ) -> Dict[str, Any]:
        
        # Template
        template_id, params = detect_template_from_question(query)
        params.update({"retrieved_context": context, "user_query": query})
        params["user_plan"] = self.subscription_plan

        if template_id == "rag":
            params["template_ids_note"] = get_rag_template_ids_note()

        prompt = build_prompt_from_template(template_id, params)

        max_context_chars_cap = None
        try:
            mcc = self.tier_config.get("max_context_chars")
            if mcc is not None:
                max_context_chars_cap = int(mcc)
        except Exception:
            max_context_chars_cap = None

        from src.utils.tokenizer_service import count_prompt_tokens

        token_counts = count_prompt_tokens(prompt_text=prompt)
        actual_input = int(token_counts.get("total_input") or 0)

        validate_input_tokens(
            actual_input,
            self.tier_config,
            str(self.subscription_plan or "free"),
        )

        max_output_tokens, calc_reason = calculate_dynamic_max_output(
            self.tier_config,
            actual_input,
            str(self.subscription_plan or "free"),
        )
        plan_max_out = int(self.tier_config.get("max_output_tokens") or max_output_tokens)

        # Call LLM
        answer = ""
        llm_model = settings.MISTRAL_MODEL
        usage = {}

        finish_reason = ""
        plan_output_cap: Optional[int] = plan_max_out
        max_tokens_used: Optional[int] = None
        was_truncated = False

        if settings.MISTRAL_ENABLED:
            try:
                response = call_mistral_chat(
                    prompt,
                    settings.MISTRAL_API_KEY,
                    llm_model,
                    max_output_tokens=max_output_tokens,
                    plan_max_tokens=max_output_tokens,
                    max_context_chars_cap=max_context_chars_cap,
                    task_type="final_answer",
                    plan_type=self.subscription_plan,
                    tier_plan_max_tokens=plan_max_out,
                )
                raw = response.get("content", "")
                usage = response.get("usage", {}) or {}
                comp = int(usage.get("completion_tokens") or 0)
                processed, was_truncated = handle_finish_reason(
                    raw,
                    str(response.get("finish_reason") or ""),
                    max_output_tokens,
                    plan_max_out,
                    str(self.subscription_plan or "free"),
                    completion_tokens=comp,
                )
                answer = clean_markdown_formatting(processed)
                llm_model = response.get("model", llm_model)  # Update if different
                finish_reason = str(response.get("finish_reason") or "")
                max_tokens_used = response.get("max_tokens_used")
                plan_output_cap = response.get("plan_output_cap", plan_output_cap)

                # Truncation detection + single auto-continue call
                if _is_truncation_suspected(answer):
                    logger.warning("⚠ Possible truncation detected in LLM answer; attempting auto-continue.")
                    try:
                        continue_prompt = f"{prompt}\n\nContinue from where you stopped. Do not repeat."
                        cont_counts = count_prompt_tokens(prompt_text=continue_prompt)
                        cont_in = int(cont_counts.get("total_input") or 0)
                        cont_max_out, _ = calculate_dynamic_max_output(
                            self.tier_config,
                            cont_in,
                            str(self.subscription_plan or "free"),
                        )
                        cont_response = call_mistral_chat(
                            continue_prompt,
                            settings.MISTRAL_API_KEY,
                            llm_model,
                            max_output_tokens=cont_max_out,
                            plan_max_tokens=cont_max_out,
                            max_context_chars_cap=max_context_chars_cap,
                            task_type="final_answer",
                            plan_type=self.subscription_plan,
                            tier_plan_max_tokens=plan_max_out,
                        )
                        cont_raw = cont_response.get("content", "")
                        cont_usage = cont_response.get("usage", {}) or {}
                        cont_comp = int(cont_usage.get("completion_tokens") or 0)
                        cont_processed, cont_trunc = handle_finish_reason(
                            cont_raw,
                            str(cont_response.get("finish_reason") or ""),
                            cont_max_out,
                            plan_max_out,
                            str(self.subscription_plan or "free"),
                            completion_tokens=cont_comp,
                        )
                        cont_answer = clean_markdown_formatting(cont_processed)
                        if cont_answer:
                            answer = f"{answer.rstrip()}\n\n{cont_answer}"
                            usage = {
                                "prompt_tokens": (usage.get("prompt_tokens", 0) or 0)
                                + (cont_usage.get("prompt_tokens", 0) or 0),
                                "completion_tokens": (usage.get("completion_tokens", 0) or 0)
                                + (cont_usage.get("completion_tokens", 0) or 0),
                                "total_tokens": (usage.get("total_tokens", 0) or 0)
                                + (cont_usage.get("total_tokens", 0) or 0),
                            }
                        finish_reason = str(cont_response.get("finish_reason") or finish_reason)
                        max_tokens_used = cont_response.get("max_tokens_used", max_tokens_used)
                        plan_output_cap = cont_response.get("plan_output_cap", plan_output_cap)
                        was_truncated = was_truncated or cont_trunc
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
            except Exception as e:
                logger.warning(f"⚠ Error: {e}", exc_info=True)
                
        # Auto-tag
        tags = []
        try:
            from src.rag_service.application.tagging_service import tag_response
            tags = tag_response(answer, query)
        except Exception as e:
            logger.warning(f"⚠ Error: {e}", exc_info=True)
        
        # Multi-lang
        lang_response = None
        try:
            from src.rag_service.application.multilang_service import build_language_response
            lang_response = build_language_response(
                answer,
                include_tamil=True,
                plan_type=self.subscription_plan,
            )
        except Exception as e:
            logger.warning(f"⚠ Error: {e}", exc_info=True)
        
        return {
            "answer": answer,
            "tags": tags,
            "language_response": lang_response,
            "usage": usage,
            "model": llm_model,
            "finish_reason": finish_reason or None,
            "max_tokens_used": max_tokens_used,
            "plan_output_cap": plan_output_cap,
            "max_output_used": max_output_tokens,
            "plan_max_output": plan_max_out,
            "dynamic_output_reason": calc_reason,
            "calc_reason": calc_reason,
            "actual_input_tokens": actual_input,
            "actual_input": actual_input,
            "max_output_tokens": max_output_tokens,
            "was_truncated": was_truncated,
        }

    def _save_response(self, query_row, answer_data, chunks, start_time, retrieval_method: str = "dense"):
        usage = answer_data.get("usage", {}) or {}
        latency = int((time.time() - start_time) * 1000)
        retrieved_context_ids = [c.get("id") for c in chunks if c.get("id")]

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
        if answer_data.get("finish_reason") is not None:
            response_metadata["finish_reason"] = answer_data.get("finish_reason")
        if answer_data.get("plan_output_cap") is not None:
            response_metadata["plan_output_cap"] = answer_data.get("plan_output_cap")
        if answer_data.get("web_search_used") is not None:
            response_metadata["web_search_used"] = bool(answer_data.get("web_search_used"))
        if answer_data.get("web_sources") is not None:
            response_metadata["web_sources"] = answer_data.get("web_sources")
        if answer_data.get("web_search_reason") is not None:
            response_metadata["web_search_reason"] = answer_data.get("web_search_reason")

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
            logger.warning(f"⚠ Error: {e}", exc_info=True)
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
        from src.utils.tokenizer_service import sanitize_user_query

        new_text = sanitize_user_query(new_text)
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
        question_override: Optional[str] = None,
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
        question = (question_override or query_row.query_text or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="Query has no text")
        from src.utils.tokenizer_service import sanitize_user_query

        question = sanitize_user_query(question)
        if not question:
            raise HTTPException(status_code=400, detail="Query has no text")
        debug_log("🔥 REGENERATE_CHAT STARTED")
        start_time = time.time()
        try:
            debug_log("STEP 2: Query expansion")
            expanded_query, important_words = self._expand_query(
                question, query_expansion_enabled, expansion_strategy
            )
            debug_log("STEP 1: Retrieval")
            chunks = await self._retrieve_documents(
                question, expanded_query, limit, reranking_enabled, hybrid_retrieval_enabled
            )
            chunks = self._prepare_content(
                chunks, question, limit, reranking_enabled, reranker_type
            )
            debug_log("STEP 4: Context build")
            context = self._build_context(chunks)
            category = (getattr(query_row, "category", None) or "").strip() or _detect_category_safe(
                question
            )
            context, web_response = await self._maybe_augment_context_with_web(
                question, category, context
            )
            debug_log("STEP 5: LLM generation")
            answer_data = await self._generate_answer(
                question, context, chunks, important_words
            )
            answer_data["web_search_used"] = web_response.search_used
            answer_data["web_sources"] = [
                {"title": r.title, "url": r.url} for r in web_response.results
            ]
            answer_data["web_search_reason"] = web_response.reason
            latency_ms = int((time.time() - start_time) * 1000)
            web_meta = {
                "web_search_used": bool(answer_data.get("web_search_used")),
                "web_sources": answer_data.get("web_sources") or [],
                "web_search_reason": answer_data.get("web_search_reason"),
            }
            crud.update_response_content(
                self.db,
                response_id=response_row.id,
                response_text=answer_data["answer"],
                retrieved_context_ids=[c.get("id") for c in chunks if c.get("id")],
                llm_model=answer_data.get("model"),
                latency_ms=latency_ms,
                tags=answer_data.get("tags"),
                language_response=answer_data.get("language_response"),
                response_metadata_merge=web_meta,
            )
            return {
                "answer": answer_data["answer"],
                "important_words": important_words,
                "language_response": answer_data.get("language_response"),
                "tags": answer_data.get("tags", []),
                "query_id": query_id,
                "response_id": response_row.id,
                "finish_reason": answer_data.get("finish_reason"),
                "max_tokens_used": answer_data.get("max_tokens_used"),
                "plan_output_cap": answer_data.get("plan_output_cap"),
                "max_output_used": answer_data.get("max_output_used"),
                "plan_max_output": answer_data.get("plan_max_output"),
                "dynamic_output_reason": answer_data.get("dynamic_output_reason"),
                "actual_input_tokens": answer_data.get("actual_input_tokens"),
                "web_search_used": answer_data.get("web_search_used", False),
                "web_sources": answer_data.get("web_sources") or [],
                "web_search_reason": answer_data.get("web_search_reason"),
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"🔥 REGENERATE FAILED: {e}", exc_info=True)
            
            import traceback
            traceback.print_exc()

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
                except Exception as e:
                    logger.warning(f"⚠ Error: {e}", exc_info=True)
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
                max_output_tokens=200,
                task_type="title",
                plan_type=self.subscription_plan,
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
            logger.warning(f"⚠ Error: {e}", exc_info=True)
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
