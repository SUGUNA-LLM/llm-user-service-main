"""
Test script to verify query expansion fix for Settings.get() error
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

def test_settings_attribute_access():
    """Test that Settings can be accessed via attributes, not .get() method"""
    print("\n[TEST 1] Settings attribute access")
    try:
        from src.shared.config import settings
        
        # These should work - direct attribute access
        value = settings.QUERY_EXPANSION_STRATEGY
        print(f"  [OK] QUERY_EXPANSION_STRATEGY = {value}")
        
        max_context = settings.MAX_CONTEXT_CHARS
        print(f"  [OK] MAX_CONTEXT_CHARS = {max_context}")
        
        # Verify it has the correct default value
        assert value == "hybrid", f"Expected 'hybrid', got {value}"
        assert max_context == 10000, f"Expected 10000, got {max_context}"
        
        print("  [PASS] Settings attributes work correctly!")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False

def test_parse_strategy():
    """Test the parse_strategy function works with settings attribute"""
    print("\n[TEST 2] parse_strategy function")
    try:
        from src.rag_service.application.query_expansion_service import parse_strategy, ExpansionStrategy
        from src.shared.config import settings
        
        # Test with settings attribute (the fixed way)
        strategy = settings.QUERY_EXPANSION_STRATEGY
        enum_val = parse_strategy(strategy)
        print(f"  [OK] parse_strategy('{strategy}') = {enum_val}")
        
        assert enum_val == ExpansionStrategy.hybrid, f"Expected hybrid, got {enum_val}"
        
        print("  [PASS] parse_strategy works correctly!")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False

def test_query_expansion_service_init():
    """Test that QueryExpansionService initializes without errors"""
    print("\n[TEST 3] QueryExpansionService initialization")
    try:
        from src.rag_service.application.query_expansion_service import get_expansion_service
        
        service = get_expansion_service()
        print(f"  [OK] Service initialized: {service}")
        print(f"  [OK] Available strategies: {service.get_available_strategies()}")
        
        print("  [PASS] QueryExpansionService initialized successfully!")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False

def test_expand_query_method():
    """Test the fixed _expand_query method in ChatService"""
    print("\n[TEST 4] ChatService._expand_query method")
    try:
        from unittest.mock import MagicMock
        from src.chat_service.application.chat_service import ChatService
        from src.shared.config import settings
        
        # Create mock database
        mock_db = MagicMock()
        
        # Create ChatService instance
        chat_service = ChatService(db=mock_db)
        
        # Test the fixed _expand_query method with a simple query
        test_query = "What is tax deduction"
        
        # This should NOT raise "'Settings' object has no attribute 'get'" error anymore
        expanded_query, important_words = chat_service._expand_query(
            test_query,
            enabled=True,
            strategy=None  # Will use settings.QUERY_EXPANSION_STRATEGY
        )
        
        print(f"  [OK] Original query: '{test_query}'")
        print(f"  [OK] Expanded query: '{expanded_query}'")
        print(f"  [OK] Important words: {important_words}")
        
        # Should return at least the original query
        assert isinstance(expanded_query, str), "Expanded query should be a string"
        assert isinstance(important_words, list), "Important words should be a list"
        
        print("  [PASS] _expand_query method works correctly!")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 70)
    print("TESTING QUERY EXPANSION FIX")
    print("=" * 70)
    
    results = []
    
    # Run all tests
    results.append(("Settings attribute access", test_settings_attribute_access()))
    results.append(("parse_strategy function", test_parse_strategy()))
    results.append(("QueryExpansionService init", test_query_expansion_service_init()))
    results.append(("ChatService._expand_query", test_expand_query_method()))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status}: {test_name}")
    
    print("=" * 70)
    print(f"Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n[SUCCESS] ALL TESTS PASSED! The fix is working correctly!")
        return 0
    else:
        print(f"\n[ERROR] {total - passed} test(s) failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
