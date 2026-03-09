# src/followup_service/domain/followup_detector.py
import re

class FollowupDetector:
    """
    Detects if a question is likely a follow-up question that needs context
    from previous interactions.
    """
    
    # List of contextual markers based on project requirements
    CONTEXTUAL_MARKERS = {
        "it", "this", "that", "they", "them", "their", "those", "his", "her"
    }

    @classmethod
    def is_followup(cls, question: str) -> bool:
        """
        Detects follow-up questions using contextual pronoun markers.
        
        Args:
            question: The user's input string
            
        Returns:
            True if the question contains contextual markers, False otherwise.
        """
        if not question:
            return False
            
        # Tokenize question using regex (lowercase, alphabetic sequences only)
        # This prevents matching substrings like 'hit' for 'it'
        tokens = set(re.findall(r'\b[a-zA-Z]+\b', question.lower()))
        
        # Check for intersection between markers and tokens
        return bool(tokens.intersection(cls.CONTEXTUAL_MARKERS))
