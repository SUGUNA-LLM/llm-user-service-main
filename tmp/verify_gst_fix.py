
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from rag_service.infrastructure.prompt_templates import detect_template_from_question, get_prompt

def test_gst_detection_fix():
    print("Verifying GST detection fix...")
    
    # Test case 1: "What is GST?"
    query1 = "What is GST?"
    template_id1, params1 = detect_template_from_question(query1)
    print(f"Test 1: '{query1}' -> Expected: 'gst_expert', Got: '{template_id1}'")
    assert template_id1 == "gst_expert"
    
    # Test case 2: General GST query
    query2 = "Tell me about GST registration"
    template_id2, params2 = detect_template_from_question(query2)
    print(f"Test 2: '{query2}' -> Expected: 'gst_expert', Got: '{template_id2}'")
    # Note: This might match 'gst_process' because of 'gst registration'. 
    # Let's see what happens.
    assert template_id2 == "gst_expert"
    
    # Test case 3: Non-GST definition (should still be 'definition')
    query3 = "What is Income Tax?"
    template_id3, params3 = detect_template_from_question(query3)
    print(f"Test 3: '{query3}' -> Expected: 'definition', Got: '{template_id3}'")
    assert template_id3 == "definition"
    
    # Test case 4: Verify prompt generation for "What is GST?" (No context)
    prompt = get_prompt(template_id1, user_query=query1, retrieved_context="")
    print("\n--- Final Prompt for 'What is GST?' ---")
    print(prompt[:500] + "...")
    
    assert "Senior Indian GST Expert" in prompt
    assert "🔍 ASSISTANT GUIDANCE:" in prompt
    assert "🛑 CRITICAL SYSTEM INSTRUCTION 🛑" not in prompt
    
    print("\n[SUCCESS] Verification successful!")

if __name__ == "__main__":
    try:
        test_gst_detection_fix()
    except Exception as e:
        print(f"\n[FAILED] Verification failed: {e}")
        import traceback
        traceback.print_exc()
