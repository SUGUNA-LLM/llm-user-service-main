import logging
import time
import uuid
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional, List

from sqlalchemy.orm import Session
from fastapi import HTTPException

from src.shared import schemas
from src.db_service import crud
from src.shared.config import settings
from src.shared.monitoring import monitoring
from src.rag_service.infrastructure.openrouter import call_openrouter_chat
from src.rag_service.infrastructure.llm_service import clean_markdown_formatting, highlight_answer_with_keywords
from src.rag_service.infrastructure.prompt_templates import (
    detect_template_from_question,
    build_prompt_from_template,
    get_rag_template_ids_note
)
from src.vector_service.infrastructure.vector_search import semantic_search

logger = logging.getLogger("fintax")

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
        hybrid_retrieval_enabled: bool = False,
        query_expansion_enabled: bool = True,
        expansion_strategy: Optional[str] = None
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
        
        # 2. Save Initial Query
        query_row = crud.create_query(self.db, payload)
        self._track_session(payload.session_id)

        try:
            # 3. Query Expansion
            expanded_query, important_words = self._expand_query(
                question, query_expansion_enabled, expansion_strategy
            )

            # 4. Retrieval
            chunks = await self._retrieve_documents(
                question, 
                expanded_query, 
                limit, 
                reranking_enabled, 
                hybrid_retrieval_enabled
            )

            # 5. Reranking & Preparation
            chunks = self._prepare_content(
                chunks, 
                question, 
                limit, 
                reranking_enabled, 
                reranker_type
            )

            # 6. Context Building
            context = self._build_context(chunks)

            # 7. LLM Generation
            answer_data = await self._generate_answer(
                question, 
                context, 
                chunks, 
                important_words
            )
            
            # 8. Save Response
            response_row = self._save_response(
                query_row, 
                answer_data, 
                chunks, 
                start_time
            )

            # 9. Create ChatMessage (for feedback linkage)
            chat_message = self._create_chat_message(
                payload.session_id, 
                query_row.id, 
                response_row.id, 
                answer_data.get("tags"),
                payload.user_id  # Pass actual user_id
            )

            return {
                "answer": answer_data["answer"],
                "reply": answer_data["answer"], # Frontend compatibility
                "important_words": important_words,
                "language_response": answer_data.get("language_response"),
                "tags": answer_data.get("tags", []),
                "query_id": query_row.id,
                "response_id": response_row.id,
                "message_id": chat_message.id if chat_message else None, # Actual chat_message.id
                "session_id": payload.session_id
            }

        except Exception as e:
            logger.error(f"❌ RAG Pipeline failed: {e}", exc_info=True)
            self._record_failure(question, start_time, e, payload.session_id)
            raise HTTPException(status_code=500, detail=str(e))

    def _ensure_session(self, payload: schemas.QueryCreate):
        """
        Ensure an active session exists for the user.
        Reuses existing active session or creates a new one if none exists.
        """
        try:
            from src.auth_service.application.session_service import get_or_create_active_session
            user_id = payload.user_id or "anonymous"
            
            # Get or create active session for this user
            active_session = get_or_create_active_session(self.db, user_id)
            payload.session_id = active_session.session_id
            
            logger.info(f"Using session {payload.session_id} for user {user_id}")
        except Exception as e:
            logger.error(f"Failed to ensure session: {e}", exc_info=True)
            # Fallback: generate a new session_id if service fails
            date_str = datetime.now().strftime("%d%m%Y")
            payload.session_id = f"{date_str}-{uuid.uuid4().hex[:8]}"
            logger.warning(f"Fallback: Generated new session_id {payload.session_id}")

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
        
        try:
            if hybrid_enabled:
                from src.vector_service.infrastructure.hybrid_retrieval import hybrid_retrieve
                from src.vector_service.infrastructure.search_service import get_search_service
                
                sparse = get_search_service().get_retriever()
                results = hybrid_retrieve(
                    self.db, 
                    search_query, 
                    query_embedding, 
                    sparse, 
                    k=search_limit
                )
                # Normalize results
                return [
                    {
                        "id": r.get("doc", {}).get("id"),
                        "text": r.get("doc", {}).get("content", ""),
                        "metadata": r.get("doc", {}).get("metadata", {}),
                        "score": r.get("score", 0.0)
                    } 
                    for r in results
                ]
            else:
                return semantic_search(self.db, query_embedding, top_k=search_limit)
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            # Fallback to dense if hybrid failed
            if hybrid_enabled:
                 return semantic_search(self.db, query_embedding, top_k=search_limit)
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
                    except:
                        pass
                
                valid_chunks = service.rerank(query, valid_chunks, limit, r_type)
            except Exception as e:
                logger.warning(f"Reranking failed: {e}")
                valid_chunks = valid_chunks[:limit]
        else:
            valid_chunks = valid_chunks[:limit]
            
        return valid_chunks

    def _build_context(self, chunks: List[Dict]) -> str:
        if not chunks:
            return "No specific context available."
            
        context_parts = []
        current_len = 0
        MAX_CHARS = settings.MAX_CONTEXT_CHARS
        
        for c in chunks:
            text = c.get("text", "")
            meta = c.get("metadata", {})
            source = meta.get("source", "unknown")
            
            block = f"[Source: {source}]\n{text}\n\n"
            if current_len + len(block) > MAX_CHARS:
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
        
        if template_id == "rag":
            params["template_ids_note"] = get_rag_template_ids_note()
            
        prompt = build_prompt_from_template(template_id, params)
        
        # Call LLM
        answer = ""
        llm_model = settings.OPENROUTER_MODEL
        usage = {}
        
        if settings.MISTRAL_ENABLED:
            try:
                response = call_openrouter_chat(
                    prompt, 
                    settings.OPENROUTER_API_KEY, 
                    llm_model
                )
                raw = response.get("content", "")
                answer = clean_markdown_formatting(raw)
                usage = response.get("usage", {})
                llm_model = response.get("model", llm_model) # Update if different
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

    def _save_response(self, query_row, answer_data, chunks, start_time):
        usage = answer_data.get("usage", {})
        latency = int((time.time() - start_time) * 1000)
        
        response_create = schemas.ResponseCreate(
            query_id=query_row.id,
            response_text=answer_data["answer"],
            retrieved_context_ids=[c.get("id") for c in chunks if c.get("id")],
            llm_model=answer_data.get("model"),
            latency_ms=latency,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            tags=answer_data.get("tags"),
            language_response=answer_data.get("language_response")
        )
        return crud.create_response(self.db, response_create)

    def _create_chat_message(self, session_id, query_id, response_id, tags, user_id=None):
        try:
            from src.auth_service.application.session_service import get_or_create_session
            # Use actual user_id or fallback to "anonymous"
            actual_user_id = user_id or "anonymous"
            # Ensure session exists first with correct user_id
            get_or_create_session(self.db, session_id=session_id, user_id=actual_user_id)
            
            msg = schemas.ChatMessageCreate(
                session_id=session_id,
                query_id=query_id,
                response_id=response_id,
                tags=tags,
                react=False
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
    # Reaction Service Methods
    # =============================================================================

    def save_reaction(self, user_id: str, message_id: int, reaction: str):
        """
        Save or update a reaction for a user and message.
        If user already reacted → update reaction
        Else → insert new row
        
        Args:
            user_id: User identifier
            message_id: Message ID to react to
            reaction: Emoji string (e.g., "👍", "❤️", "😂")
        
        Returns:
            MessageReaction model instance
        """
        # Verify message exists and belongs to user (optional check)
        msg = crud.get_chat_message_by_id(self.db, message_id)
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found")
        
        # Save or update reaction
        return crud.save_or_update_reaction(self.db, user_id, message_id, reaction)

    def get_reactions_for_message(self, message_id: int) -> Dict[str, Any]:
        """
        Get reaction counts grouped by emoji for a specific message.
        
        Args:
            message_id: Message ID to get reactions for
        
        Returns:
            Dictionary with reaction summary:
            {
                "message_id": int,
                "reactions": [{"reaction": "👍", "count": 5}, ...],
                "total_reactions": int
            }
        """
        # Verify message exists
        msg = crud.get_chat_message_by_id(self.db, message_id)
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found")
        
        # Get reaction counts grouped by emoji
        reaction_counts = crud.get_reactions_for_message(self.db, message_id)
        
        # Calculate total reactions
        total = sum(r["count"] for r in reaction_counts)
        
        return {
            "message_id": message_id,
            "reactions": reaction_counts,
            "total_reactions": total
        }
