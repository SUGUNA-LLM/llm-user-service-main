import sys
import os
from unittest.mock import MagicMock

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock dependencies before importing QueryRewriter
sys.modules['src.rag_service.infrastructure.mistral'] = MagicMock()
sys.modules['src.shared.config'] = MagicMock()

from src.rag_service.application.query_rewriter import QueryRewriter

def test_query_rewriter_template():
    print("Testing QueryRewriter Prompt Template...")
    
    query = "types"
    chat_history = [
        {"role": "user", "content": "What is GST?"},
        {"role": "assistant", "content": "GST is Goods and Services Tax."}
    ]
    
    # We want to check how the prompt is constructed
    # Since rewrite calls external APIs, we'll inspect the class attribute
    
    template = QueryRewriter.PROMPT_TEMPLATE
    
    print(f"Template:\n{template}")
    
    # Check for new sections
    assert "ROLE:" in template
    assert "OBJECTIVE:" in template
    assert "INSTRUCTIONS:" in template
    assert "Goods and Services Tax" in template
    assert "EXAMPLES:" in template
    assert "FINAL OUTPUT:" in template
    
    # check if variables are there
    assert "{query}" in template
    assert "{chat_history}" in template
    
    print("✅ QueryRewriter template verified successfully.")

if __name__ == "__main__":
    try:
        test_query_rewriter_template()
        print("Verification passed!")
    except Exception as e:
        print(f"Verification failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
