# src/followup_service/domain/followup_detector.py
import re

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
        "difference"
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
    def is_followup(cls, question: str) -> bool:
        if not question:
            return False

        question_lower = question.lower()

        # Phrase detection
        for phrase in cls.PHRASE_MARKERS:
            if phrase in question_lower:
                return True

        # Pattern detection
        for pattern in cls.FOLLOWUP_PATTERNS:
            if re.search(pattern, question_lower):
                return True

        # Tokenization
        tokens = set(re.findall(r"\b\w+\b", question_lower))

        # Context markers
        if tokens.intersection(cls.CONTEXTUAL_MARKERS):
            return True

        # Short question heuristic
        if len(tokens) <= 3:
            return True

        return False
