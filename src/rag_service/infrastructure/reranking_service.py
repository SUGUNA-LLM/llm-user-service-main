"""
Reranking Service 
Uses ONLY cross-encoder/ms-marco-MiniLM-L-6-v2 (local, free)

Kept:
  - Cross-encoder   (fast, free, runs locally, best for Fintax)
  - Advanced scoring (exact match boost, section boost, generic penalty)
"""

# ── Standard library imports ──────────────────────────────────────────────────
import re                          # Regular expressions — text pattern matching
import logging                     # Server logs — info, warning, error messages
from enum import Enum

# ── Type hints ────────────────────────────────────────────────────────────────
from typing import List, Dict, Optional, Union   # Python type hints for clarity


class RerankerType(str, Enum):
    """
    Reranker backends exposed by the API (query param reranker_type).
    Only cross-encoder is fully implemented locally; other values gracefully
    fall back to the same pipeline until optional integrations are enabled.
    """
    cross_encoder = "cross-encoder"
    cohere = "cohere"
    bge = "bge"
    llm = "llm"

# ── Logger setup ──────────────────────────────────────────────────────────────
logger = logging.getLogger("fintax")
# "fintax" named logger — all logs appear as: fintax - INFO - message


# ─────────────────────────────────────────────────────────────────────────────
# RerankingService class
# ─────────────────────────────────────────────────────────────────────────────
class RerankingService:
    """
    Reranking service using cross-encoder model (local, free).

    What it does:
      1. Embedding search returns top 20 chunks from PostgreSQL
      2. This service scores each chunk against the query
      3. Returns best 5 chunks → sent to Mistral LLM

    Why rerank?
      Embedding search finds "similar" text.
      Cross-encoder finds "most relevant" text.
      Better chunks → better answers → happier users.
    """

    def __init__(self):
        # _model will hold the loaded CrossEncoder model
        # None until _load_model() succeeds
        self._model = None

        # Track if model loaded successfully
        self._is_ready = False

        # Try to load the model on startup
        self._load_model()


    def _load_model(self) -> None:
        """
        Load cross-encoder model from HuggingFace (first time only).
        After first download (~90MB), loads from local cache instantly.

        Model: cross-encoder/ms-marco-MiniLM-L-6-v2
          - Size: ~90MB
          - Speed: ~50-200ms for 20 chunks
          - Cost: Rs.0 (runs on CPU, no API)
          - Quality: Excellent for English tax text
        """
        try:
            # Import sentence_transformers library
            # Install: pip install sentence-transformers
            from sentence_transformers import CrossEncoder

            # Load model — first time downloads from HuggingFace
            # After that, loads from: ~/.cache/huggingface/hub/
            self._model = CrossEncoder(
                model_name_or_path='cross-encoder/ms-marco-MiniLM-L-6-v2',
                device='cpu',   # Use CPU (no GPU needed for this model)
            )

            # Mark as ready
            self._is_ready = True

            logger.info("✅ Reranker loaded: cross-encoder/ms-marco-MiniLM-L-6-v2")

        except ImportError:
            # sentence-transformers not installed
            logger.warning(
                "⚠️ sentence-transformers not installed. "
                "Reranking disabled. "
                "Install: pip install sentence-transformers"
            )
            self._is_ready = False

        except Exception as e:
            # Any other error (network, disk, etc.)
            logger.error(f"❌ Reranker load failed: {e}", exc_info=True)
            self._is_ready = False


    def is_available(self) -> bool:
        """
        Check if reranker is ready to use.
        Returns True only if model loaded successfully.

        Usage:
            if reranker.is_available():
                chunks = reranker.rerank(query, chunks)
        """
        return self._is_ready and self._model is not None

    def get_available_types(self) -> List[str]:
        """
        Types advertised to health/admin endpoints.
        Cross-encoder is listed when the neural model loaded; heuristic-only
        path still runs inside rerank() when the model is unavailable.
        """
        if self._is_ready and self._model is not None:
            return [RerankerType.cross_encoder.value]
        return []

    def rerank(
        self,
        query        : str,
        chunks       : List[Dict],
        top_k        : int = 5,
        initial_limit: int = 20,
        reranker_type: Optional[Union[RerankerType, str]] = None,
    ) -> List[Dict]:
        """
        Main reranking function.

        Process:
          Step 1: Take top 20 chunks from embedding search
          Step 2: Score each chunk against query (cross-encoder)
          Step 3: Apply advanced scoring (boost/penalize)
          Step 4: Return best 5 chunks

        Args:
            query:         User's question (e.g. "What is GST rate?")
            chunks:        List of chunk dicts from PostgreSQL search
            top_k:         How many chunks to return (default: 5)
            initial_limit: How many chunks to rerank at once (default: 20)

        Returns:
            List of best chunks (max top_k), sorted by relevance score
        """

        # Safety: return empty if no chunks given
        if not chunks:
            return []

        # Normalize reranker_type (API may pass string; callers may pass enum)
        if isinstance(reranker_type, str) and reranker_type.strip():
            try:
                reranker_type = RerankerType(reranker_type.strip().lower())
            except ValueError:
                logger.warning("Unknown reranker_type=%r; using cross-encoder pipeline", reranker_type)
                reranker_type = RerankerType.cross_encoder
        elif reranker_type is None:
            pass
        elif not isinstance(reranker_type, RerankerType):
            reranker_type = RerankerType.cross_encoder

        if reranker_type is not None and reranker_type != RerankerType.cross_encoder:
            logger.debug(
                "Reranker type %s requested; using cross-encoder + advanced scoring pipeline (enterprise fallback).",
                reranker_type.value,
            )

        # Safety: fix invalid top_k / initial_limit values
        top_k         = max(1, int(top_k or 1))
        initial_limit = max(top_k, int(initial_limit or top_k))
        initial_limit = min(initial_limit, len(chunks))   # Can't exceed available chunks

        # Take only the first `initial_limit` chunks for reranking
        # (embedding search already sorted by rough similarity)
        chunks_to_score = chunks[:initial_limit]

        # If model not ready, fall back to advanced scoring only
        if not self.is_available():
            logger.warning("⚠️ Reranker not ready. Using basic scoring only.")
            return self._apply_advanced_scoring(query, chunks_to_score, top_k)

        try:
            # Step 1: Cross-encoder scoring
            scored_chunks = self._score_with_cross_encoder(query, chunks_to_score)

            # Step 2: Advanced scoring (boost + penalty)
            # Returns final top_k chunks sorted by enhanced score
            return self._apply_advanced_scoring(query, scored_chunks, top_k)

        except Exception as e:
            # If cross-encoder fails for any reason → fallback
            logger.error(f"❌ Reranking error: {e}. Falling back to basic scoring.")
            return self._apply_advanced_scoring(query, chunks_to_score, top_k)


    def _score_with_cross_encoder(
        self,
        query : str,
        chunks: List[Dict],
    ) -> List[Dict]:
        """
        Score each chunk against the query using cross-encoder model.

        How cross-encoder works:
          Input:  (query, chunk_text) pair
          Output: relevance score (float)

          The model reads BOTH texts together and judges relevance.
          This is more accurate than embedding similarity.

        Example:
          query = "What is GST rate for mobile phones?"
          chunk1 = "GST rate for mobile phones is 18%..."  → score: 0.95
          chunk2 = "Income tax slab for 2024..."           → score: 0.03
          chunk3 = "GST registration threshold..."         → score: 0.41

        Args:
            query:  User's question string
            chunks: List of chunk dicts with 'text' or 'content' key

        Returns:
            Same chunks list with 'score' key added to each chunk dict
        """

        # Build (query, chunk_text) pairs for model input
        pairs = []
        for chunk in chunks:
            # Chunks may use 'text' or 'content' as key — handle both
            chunk_text = chunk.get("text", chunk.get("content", ""))
            pairs.append([query, chunk_text])

        # Get raw scores from cross-encoder model
        # scores is a numpy array of floats (can be negative, no fixed range)
        raw_scores = self._model.predict(pairs)

        # Normalize scores to [0.0, 1.0] range
        # This makes comparison and boosting easier
        if len(raw_scores) > 0:
            min_s = min(raw_scores)
            max_s = max(raw_scores)

            if max_s > min_s:
                # Standard min-max normalization
                # Formula: (score - min) / (max - min)
                normalized = [
                    (s - min_s) / (max_s - min_s)
                    for s in raw_scores
                ]
            else:
                # All scores same → assign 0.5 to everyone
                normalized = [0.5] * len(raw_scores)
        else:
            normalized = []

        # Add normalized score to each chunk dict
        scored_chunks = []
        for chunk, score in zip(chunks, normalized):
            chunk_copy = chunk.copy()          # Don't mutate original
            chunk_copy["score"] = float(score) # Add score key
            scored_chunks.append(chunk_copy)

        # Sort by score descending (best first)
        scored_chunks.sort(key=lambda x: x.get("score", 0), reverse=True)

        return scored_chunks


    def _apply_advanced_scoring(
        self,
        query : str,
        chunks: List[Dict],
        top_k : int,
    ) -> List[Dict]:
        """
        Apply advanced scoring on top of cross-encoder scores.

        Three adjustments:
          1. Exact match boost  (+0 to +0.3)  ← chunk has exact query words
          2. Section match boost(+0 to +0.2)  ← chunk mentions query section
          3. Generic penalty    (-0 to -0.3)  ← chunk is too vague

        Final formula:
          enhanced_score = base_score
                         + (exact_match  × 0.3)
                         + (section_match × 0.2)
                         - (generic_penalty × 0.3)

          Clamped to [0.0, 1.0] range.

        Args:
            query:  User's question
            chunks: Chunks with 'score' key from cross-encoder
            top_k:  How many to return

        Returns:
            top_k chunks sorted by enhanced_score
        """

        if not chunks:
            return []

        result = []

        for chunk in chunks:
            # Get chunk text for analysis
            chunk_text = chunk.get("text", chunk.get("content", ""))

            # Base score from cross-encoder (or 0.5 if not scored yet)
            base_score = chunk.get("score", 0.5)
            if not isinstance(base_score, (int, float)):
                base_score = 0.5

            # Calculate 3 adjustment values (each returns 0.0 to 1.0)
            exact  = self._exact_match_score(query, chunk_text)
            section= self._section_match_score(query, chunk_text)
            penalty= self._generic_penalty(chunk_text)

            # Apply formula
            enhanced = (
                base_score
                + exact   * 0.3    # boost up to +0.30
                + section * 0.2    # boost up to +0.20
                - penalty * 0.3    # penalize up to -0.30
            )

            # Clamp to valid range
            enhanced = max(0.0, min(1.0, enhanced))

            # Copy chunk and add scoring metadata
            chunk_out = chunk.copy()
            chunk_out["score"] = enhanced
            # Debug info (won't appear in user response)
            chunk_out["_score_detail"] = {
                "base"    : round(base_score, 3),
                "exact"   : round(exact, 3),
                "section" : round(section, 3),
                "penalty" : round(penalty, 3),
                "final"   : round(enhanced, 3),
            }
            result.append(chunk_out)

        # Sort by final enhanced score (best first)
        result.sort(key=lambda x: x.get("score", 0), reverse=True)

        # Return only top_k chunks
        return result[:top_k]


    def _exact_match_score(self, query: str, chunk_text: str) -> float:
        """
        Score how well query words appear in chunk (0.0 to 1.0).

        Checks 3 things:
          1. Full query phrase in chunk    → +0.8 or +0.9
          2. All important words match     → up to +0.5
          3. Consecutive word pairs match  → +0.2

        Example:
          query = "GST rate mobile phones"
          chunk has "GST rate for mobile phones is 18%"
          → score: 1.0 (full phrase match + all words match)
        """
        score      = 0.0
        q_lower    = query.lower()
        c_lower    = chunk_text.lower()

        # Check 1: Full phrase match
        if q_lower in c_lower:
            score += 0.8     # case-insensitive match
        elif query in chunk_text:
            score += 0.9     # exact case match (stronger)

        # Check 2: All important words present
        # Only words with 3+ characters (skip "is", "a", "an", etc.)
        q_words = set(re.findall(r'\b\w{3,}\b', q_lower))
        c_words = set(re.findall(r'\b\w{3,}\b', c_lower))

        if q_words:
            matched_ratio = len(q_words & c_words) / len(q_words)
            score += matched_ratio * 0.5   # up to +0.5

        # Check 3: Consecutive word pairs (bigrams)
        # e.g. "GST rate" as a pair in chunk
        q_word_list = q_lower.split()
        if len(q_word_list) >= 2:
            for i in range(len(q_word_list) - 1):
                bigram = f"{q_word_list[i]} {q_word_list[i+1]}"
                if bigram in c_lower:
                    score += 0.2
                    break    # Count bigram match only once

        # Clamp to [0, 1]
        return min(1.0, score)


    def _section_match_score(self, query: str, chunk_text: str) -> float:
        """
        Score based on section/law references (0.0 to 1.0).

        If user asks about "Section 16 ITC" and chunk mentions
        "Section 16" → boost this chunk.

        Handles formats:
          "Section 16", "Sec 16", "S.16", "Section 16A"

        Example:
          query = "What is Section 194C TDS rate?"
          chunk has "Section 194C covers payments to contractors"
          → score: 1.0 (section mentioned)
        """
        score   = 0.0
        c_lower = chunk_text.lower()

        # Find "section NNN" patterns in query
        # e.g. "section 16", "section 194c", "section 80c"
        section_refs = re.findall(
            r'section\s+\d+[a-z]?',
            query.lower()
        )

        if not section_refs:
            return 0.0   # No section reference in query

        for section_ref in section_refs:
            # Direct mention in chunk
            if section_ref in c_lower:
                score += 0.6
                continue

            # Extract just the number part (e.g. "16" from "section 16")
            num_match = re.search(r'(\d+[a-z]?)', section_ref)
            if not num_match:
                continue

            num = num_match.group(1)

            # Check alternative formats in chunk
            alt_patterns = [
                rf'section\s+{num}\b',   # "section 16"
                rf'sec\s+{num}\b',        # "sec 16"
                rf's\.\s*{num}\b',        # "s.16"
                rf'u/s\s+{num}\b',        # "u/s 16" (under section)
            ]
            for pattern in alt_patterns:
                if re.search(pattern, c_lower, re.IGNORECASE):
                    score += 0.4
                    break   # Found one format, don't double-count

        return min(1.0, score)


    def _generic_penalty(self, chunk_text: str) -> float:
        """
        Penalize chunks that are too vague or generic (0.0 to 1.0).

        Higher penalty = more generic = lower final score.

        Checks:
          1. Generic phrases ("please refer to", "see also", etc.)
          2. Very short chunks (< 10 words)
          3. Too many stop words
          4. No specific indicators (numbers, proper nouns, tax terms)

        Example:
          chunk = "Please refer to the relevant section for more info"
          → penalty: 0.8 (very generic, no specific info)

          chunk = "GST rate under Section 9 is 18% for mobile phones"
          → penalty: 0.0 (specific, has numbers, section, tax term)
        """
        penalty    = 0.0
        c_lower    = chunk_text.lower()

        # Check 1: Generic filler phrases
        generic_phrases = [
            "for more information",
            "please refer to",
            "see also",
            "note that",
            "it is important",
            "generally speaking",
            "in general",
            "as a rule",
            "this document",
            "the following",
            "as mentioned",
            "as stated above",
            "refer to the",
        ]
        generic_count = sum(
            1 for phrase in generic_phrases
            if phrase in c_lower
        )
        if generic_count > 0:
            penalty += min(0.5, generic_count * 0.1)  # Max +0.5 from phrases

        # Check 2: Too short (< 10 words = probably incomplete chunk)
        word_count = len(chunk_text.split())
        if word_count < 10:
            penalty += 0.3    # Short chunk = not useful
        elif word_count < 20:
            penalty += 0.1    # Slightly short

        # Check 3: High ratio of stop words
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "shall", "can",
        }
        words = c_lower.split()
        if words:
            stop_ratio = sum(
                1 for w in words if w in stop_words
            ) / len(words)
            if stop_ratio > 0.3:   # More than 30% stop words
                penalty += 0.2

        # Check 4: No specific indicators (chunk has no real info)
        has_numbers  = bool(re.search(r'\d+', chunk_text))
        # Proper nouns (capitalized words not at start of sentence)
        has_capitals = bool(re.search(r'(?<!\.\s)\b[A-Z][a-z]{2,}\b', chunk_text))
        # Tax/legal terms common in Fintax KB
        has_tax_term = bool(re.search(
            r'\b(gst|itc|tds|tcs|section|rule|form|return|'
            r'tax|credit|refund|registration|cgst|sgst|igst|'
            r'hsn|pan|gstin|invoice|challan)\b',
            c_lower
        ))

        # Count how many specific indicators exist
        specificity = sum([has_numbers, has_capitals, has_tax_term])

        if specificity == 0:
            penalty += 0.3    # Completely generic — no numbers, names, or terms
        elif specificity == 1:
            penalty += 0.1    # Slightly generic

        # Clamp penalty to [0, 1]
        return min(1.0, penalty)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton pattern — one instance shared across all requests
# ─────────────────────────────────────────────────────────────────────────────

_reranking_service: Optional[RerankingService] = None


def get_reranking_service() -> RerankingService:
    """
    Get the global reranking service (creates it if first call).

    Singleton pattern:
      First call  → creates RerankingService, loads model (~2 seconds)
      Every call after → returns same instance instantly

    Usage in FastAPI:
        from .reranking_service import get_reranking_service

        reranker = get_reranking_service()
        if reranker.is_available():
            best_chunks = reranker.rerank(query, chunks, top_k=5)
    """
    global _reranking_service

    if _reranking_service is None:
        # First call — create and load model
        _reranking_service = RerankingService()

    return _reranking_service