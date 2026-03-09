# src/followup_service/domain/followup_detector.py
import re

class FollowupDetector:
    """
    Detects if a question is likely a follow-up question that needs context
    from previous interactions.
    """
    
    # List of contextual markers based on project requirements
    CONTEXTUAL_MARKERS = {
        "it", "its", "this", "that", "they", "them", "types", "benefits", "example"
    }
    
    # List of phrase markers
    PHRASE_MARKERS = [
        "how does it work",
        "why is it used",
        "who founded it",
        "how is it calculated"
    ]

    @classmethod
    def is_followup(cls, question: str) -> bool:
        """
        Detects follow-up questions using contextual pronoun and phrase markers.
        
        Args:
            question: The user's input string
            
        Returns:
            True if the question contains contextual markers, False otherwise.
        """
        if not question:
            return False
            
        question_lower = question.lower()
        
        # Check for phrase markers
        for phrase in cls.PHRASE_MARKERS:
            if phrase in question_lower:
                return True
                
        # Tokenize question using regex (lowercase, alphabetic sequences only)
        # This prevents matching substrings like 'hit' for 'it'
        tokens = set(re.findall(r'\b[a-zA-Z]+\b', question_lower))
        
        # Check for intersection between markers and tokens
        return bool(tokens.intersection(cls.CONTEXTUAL_MARKERS))
