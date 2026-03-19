import sys
import os
from unittest.mock import MagicMock

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.vector_service.infrastructure.search_logic import hybrid_retrieve, SearchResult, get_threshold

def test_dynamic_thresholding():
    print("Testing Dynamic Hybrid Retrieval Thresholding...")
    
    mock_db = MagicMock()
    
    # Case 1: Strong match (top_score = 0.8) -> Threshold should be 0.25 (strict)
    print("\n--- Scenario 1: Strong Match (Strict Threshold) ---")
    mock_dense_results_1 = [
        {"doc": {"id": "d1", "content": "High relevance chunk", "metadata": {"chunk_hash": "h1"}}, "score": 0.8, "type": "dense"},
        {"doc": {"id": "d2", "content": "Borderline relevance chunk", "metadata": {"chunk_hash": "h2"}}, "score": 0.2, "type": "dense"}
    ]
    
    import src.vector_service.infrastructure.search_logic as sl
    sl.dense_search_pgvector = MagicMock(return_value=mock_dense_results_1)
    sl.sparse_search_postgres = MagicMock(return_value=[])
    
    results_1 = hybrid_retrieve(mock_db, "query 1", [0.1]*384, k=5)
    # top_score = 0.7*0.8 + 0 = 0.56 -> get_threshold(0.56) = 0.18
    # d1_score = 0.56 (>= 0.18 -> include)
    # d2_score = 0.14 (< 0.18 -> filter)
    print(f"Results 1 count: {len(results_1)}")
    assert len(results_1) == 1
    assert results_1[0]['doc']['id'] == "d1"

    # Case 2: Very weak match (top_score = 0.2) -> Threshold should be 0.08 (loose)
    print("\n--- Scenario 2: Very Weak Match (Loose Threshold) ---")
    mock_dense_results_2 = [
        {"doc": {"id": "d3", "content": "Weak match", "metadata": {"chunk_hash": "h3"}}, "score": 0.1, "type": "dense"}
    ]
    sl.dense_search_pgvector = MagicMock(return_value=mock_dense_results_2)
    
    results_2 = hybrid_retrieve(mock_db, "query 2", [0.1]*384, k=5)
    # top_score = 0.07 -> get_threshold(0.07) = 0.08
    # d3_score = 0.07 (< 0.08 -> filter)
    # Wait, 0.07 is below 0.08, so it SHOULD be filtered.
    print(f"Results 2 count: {len(results_2)}")
    assert len(results_2) == 0
    
    # Case 3: Medium match (top_score = 0.45) -> Threshold should be 0.12 (weak-allow)
    print("\n--- Scenario 3: Medium Match ---")
    mock_dense_results_3 = [
        {"doc": {"id": "d4", "content": "Medium match", "metadata": {"chunk_hash": "h4"}}, "score": 0.5, "type": "dense"}
    ]
    sl.dense_search_pgvector = MagicMock(return_value=mock_dense_results_3)
    results_3 = hybrid_retrieve(mock_db, "query 3", [0.1]*384, k=5)
    # top_score = 0.35 -> get_threshold(0.35) = 0.12
    # d4_score = 0.35 (>= 0.12 -> include)
    print(f"Results 3 count: {len(results_3)}")
    assert len(results_3) == 1

    print("\n✅ Dynamic Thresholding Test Passed!")

if __name__ == "__main__":
    try:
        test_dynamic_thresholding()
    except Exception as e:
        print(f"❌ Test Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
