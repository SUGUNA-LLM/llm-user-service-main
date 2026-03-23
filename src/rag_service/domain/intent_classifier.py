
class IntentClassifier:

    @staticmethod
    def classify(query: str) -> str:
        q = query.lower().strip()

        if q.startswith(("who is", "what is", "define", "explain")):
            return "DEFINITION"
        elif len(q.split()) <= 2:
            return "ENTITY"
        elif any(p in q for p in ["he", "she", "it", "they", "him", "her"]):
            return "FOLLOW_UP"
        else:
            return "GENERAL"
