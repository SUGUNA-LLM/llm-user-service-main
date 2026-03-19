from src.db_service.database import SessionLocal
from src.vector_service.infrastructure.search_logic import hybrid_retrieve
from src.rag_service.infrastructure.prompt_templates import get_prompt, detect_template_from_question
from src.rag_service.infrastructure.mistral import call_mistral_chat
from src.shared.config import settings
from sentence_transformers import SentenceTransformer

def test():
    db = SessionLocal()
    try:
        query = "What is GST?"
        model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        emb = model.encode(query).tolist()
        
        results = hybrid_retrieve(db, query, emb, k=5)
        
        # Build context
        context_parts = []
        for r in results:
            doc = r["doc"]
            context_parts.append(f"[Source: {doc['metadata'].get('source', 'unknown')}]\n{doc['content']}\n\n")
        context = "".join(context_parts)[:5000]
        
        template_id, params = detect_template_from_question(query)
        params.update({"retrieved_context": context, "user_query": query})
        
        prompt = get_prompt(template_id, **params)
        ans = call_mistral_chat(prompt, settings.MISTRAL_API_KEY, settings.MISTRAL_MODEL)
        
        with open("test_chat_clean.txt", "w", encoding="utf-8") as f:
            f.write(f"RETRIEVED CHUNKS: {len(results)}\n")
            f.write("=== CONTEXT ===\n")
            f.write(context + "\n")
            f.write("=== PROMPT ===\n")
            f.write(prompt + "\n")
            f.write("=== OUTPUT ===\n")
            f.write(ans.get("content", ""))
        
    finally:
        db.close()

if __name__ == "__main__":
    test()
