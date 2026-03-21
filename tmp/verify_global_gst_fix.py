
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from rag_service.infrastructure.prompt_templates import detect_template_from_question, get_prompt

def test_global_gst_fix():
    print("Verifying Global GST Fix...")
    
    # Test case 1: "What is GST?"
    query1 = "What is GST?"
    template_id1, params1 = detect_template_from_question(query1)
    print(f"Test 1: '{query1}' -> Template: {template_id1}, Params: {params1}")
    prompt1 = get_prompt(template_id1, user_query=query1, retrieved_context="", **params1)
    assert "Senior Indian GST Expert" in prompt1
    assert "🔍 ASSISTANT GUIDANCE:" in prompt1
    
    # Test case 2: "GST registration" (Should hit gst_process)
    query2 = "Tell me about GST registration"
    template_id2, params2 = detect_template_from_question(query2)
    print(f"Test 2: '{query2}' -> Template: {template_id2}, Params: {params2}")
    prompt2 = get_prompt(template_id2, user_query=query2, retrieved_context="", **params2)
    assert "Senior Indian GST Expert" in prompt2
    assert "🔍 ASSISTANT GUIDANCE:" in prompt2
    
    # Test case 3: "CGST calculation" (Should hit computation)
    query3 = "Calculate CGST on 10000"
    template_id3, params3 = detect_template_from_question(query3)
    print(f"Test 3: '{query3}' -> Template: {template_id3}, Params: {params3}")
    prompt3 = get_prompt(template_id3, user_query=query3, retrieved_context="", **params3)
    assert "Senior Indian GST Expert" in prompt3
    assert "🔍 ASSISTANT GUIDANCE:" in prompt3
    
    # Test case 4: Non-GST query (Should be STRICT)
    query4 = "What is Income Tax?"
    template_id4, params4 = detect_template_from_question(query4)
    print(f"Test 4: '{query4}' -> Template: {template_id4}, Params: {params4}")
    prompt4 = get_prompt(template_id4, user_query=query4, retrieved_context="", **params4)
    assert "Senior Indian GST Expert" not in prompt4
    assert "🛑 CRITICAL SYSTEM INSTRUCTION 🛑" in prompt4
    
    print("\n[SUCCESS] Global GST Fix verified!")

if __name__ == "__main__":
    try:
        test_global_gst_fix()
    except Exception as e:
        print(f"\n[FAILED] Verification failed: {e}")
        import traceback
        traceback.print_exc()
