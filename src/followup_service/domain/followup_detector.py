import re
from typing import Optional, List

import spacy

_nlp = None

def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load('en_core_web_sm')
        except Exception:
            _nlp = None
    return _nlp

class FollowupDetector:
    """
    Detects if a question is likely a follow-up question that needs context
    from previous interactions.
    """

    CONTEXTUAL_MARKERS = {
        "it", "its", "this", "that", "these", "those",
        "they", "them", "their",
        "he", "she", "his", "her",
        "types", "benefits", "examples",
        "advantages", "disadvantages",
        "difference", "limit", "exemption", "penalty",
        "requirement", "rule", "section"
    }
    
    # These should NOT trigger a follow-up on their own
    FIRST_PERSON_PRONOUNS = {"i", "me", "my", "mine", "we", "us", "our", "ours"}

    # Strong keywords that usually indicate a standalone query
    STANDALONE_KEYWORDS = {
        "gst", "gstr", "section", "income", "tax", "tds", "tcs", "itr", 
        "deduction", "exemption", "audit", "compliance", "return"
    }

    PHRASE_MARKERS = [
        "how does it work",
        "why is it used",
        "who founded it",
        "how is it calculated"
    ]

    FOLLOWUP_PATTERNS = [
        r"^how\s+(does|do|did)\s+(it|this|that)",
        r"^why\s+(is|was)\s+(it|this|that)",
        r"^what\s+are\s+(its|their)",
        r"^what\s+about",
        r"^and\s",
        r"^then\s"
    ]

    @classmethod
    def is_followup(cls, question: str, previous_query: Optional[str] = None) -> bool:
        if not question:
            return False

        question_lower = question.lower()
        nlp = get_nlp()
        
        if nlp:
            doc = nlp(question_lower)
            
            # The query contains pronouns referring to previous context
            for token in doc:
                if token.pos_ == "PRON" and token.text.lower() not in cls.FIRST_PERSON_PRONOUNS:
                    return True
                    
            # The query shares named entities with the previous query
            if previous_query is not None:
                prev_doc = nlp(previous_query.lower())
                prev_ents = {ent.text for ent in prev_doc.ents if ent.text.strip()}
                curr_ents = {ent.text for ent in doc.ents if ent.text.strip()}
                if prev_ents.intersection(curr_ents):
                    return True

        # Phrase detection
        for phrase in cls.PHRASE_MARKERS:
            if phrase in question_lower:
                return True

        # Pattern detection
        for pattern in cls.FOLLOWUP_PATTERNS:
            if re.search(pattern, question_lower):
                return True

        # Tokenization fallback
        # Use regex to find words even if concatenated with digits or symbols
        tokens = set(re.findall(r"[a-zA-Z]+", question_lower))

        # Context markers (excluding first-person)
        if tokens.intersection(cls.CONTEXTUAL_MARKERS - cls.FIRST_PERSON_PRONOUNS):
            return True

        # Short question heuristic: Only if it lacks standalone keywords
        # We check if ANY standalone keyword is a SUBSTRING if tokenization fails
        has_standalone = False
        for kw in cls.STANDALONE_KEYWORDS:
            if kw in question_lower:
                has_standalone = True
                break
                
        if len(tokens) <= 3 and not has_standalone:
            return True

        return False