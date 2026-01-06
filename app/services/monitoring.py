"""
Real-time monitoring service for tracking RAG pipeline metrics.
"""
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import deque
import threading

class MonitoringService:
    """Thread-safe monitoring service for real-time metrics."""
    
    def __init__(self, max_history: int = 100):
        self.lock = threading.Lock()
        self.max_history = max_history
        
        # Request tracking
        self.requests_total = 0
        self.requests_success = 0
        self.requests_failed = 0
        
        # Pipeline step tracking
        self.query_expansions = 0
        self.retrievals = 0
        self.rerankings = 0
        self.llm_calls = 0
        
        # Performance metrics (last 100 requests)
        self.latency_history = deque(maxlen=max_history)
        self.token_history = deque(maxlen=max_history)
        self.query_expansion_history = deque(maxlen=max_history)
        self.retrieval_history = deque(maxlen=max_history)
        self.reranking_history = deque(maxlen=max_history)
        
        # Recent requests (last 50)
        self.recent_requests = deque(maxlen=50)
        
        # Cache metrics
        self.cache_hits = 0
        self.cache_misses = 0
        
        # API status
        self.api_status = {
            "postgresql": "unknown",
            "query_expansion": "unknown",
            "reranking": "unknown",
            "llm": "unknown"
        }
        
        # RAG Settings
        self.rag_settings = {
            "rag_enabled": True,
            "query_expansion_enabled": True,
            "reranking_enabled": True,
            "hybrid_retrieval_enabled": True
        }
        
        # Model Settings
        self.model_settings = {
            "mistral_enabled": True,
            "openai_enabled": False
        }
        
        # Memory function (recent queries/responses)
        self.memory = deque(maxlen=100)
        
        # Graveyard (failed/deleted items)
        self.graveyard = deque(maxlen=50)
        
        # Session tracking
        self.active_sessions = {}
        
        # Resources tracking
        self.resources = {
            "total_chunks": 0,
            "total_files": 0,
            "file_types": {},
            "kb_source_names": {}
        }
        
        # System metrics
        self.system_metrics = {
            "cpu": 0.0,
            "memory": 0.0,
            "uptime": 0
        }
    
    def record_request(
        self,
        query_text: str,
        expanded_query: Optional[str] = None,
        chunks_retrieved: int = 0,
        chunks_reranked: int = 0,
        llm_model: Optional[str] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int = 0,
        success: bool = True,
        error: Optional[str] = None,
        session_id: Optional[str] = None,
        response_text: Optional[str] = None,
        source_names: Optional[List[str]] = None
    ):
        """Record a request with all pipeline metrics."""
        with self.lock:
            self.requests_total += 1
            if success:
                self.requests_success += 1
            else:
                self.requests_failed += 1
            
            if expanded_query and expanded_query != query_text:
                self.query_expansions += 1
            
            if chunks_retrieved > 0:
                self.retrievals += 1
            
            if chunks_reranked > 0:
                self.rerankings += 1
            
            if llm_model:
                self.llm_calls += 1
            
            # Record latency
            self.latency_history.append({
                "timestamp": datetime.utcnow().isoformat(),
                "latency_ms": latency_ms
            })
            
            # Record tokens with model info
            self.token_history.append({
                "timestamp": datetime.utcnow().isoformat(),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "llm_model": llm_model
            })
            
            # Record pipeline steps
            if expanded_query:
                self.query_expansion_history.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "original": query_text[:100],
                    "expanded": expanded_query[:100]
                })
            
            if chunks_retrieved > 0:
                self.retrieval_history.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "chunks_retrieved": chunks_retrieved
                })
            
            if chunks_reranked > 0:
                self.reranking_history.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "chunks_reranked": chunks_reranked
                })
            
            # Record recent request
            request_data = {
                "timestamp": datetime.utcnow().isoformat(),
                "query": query_text[:200],
                "expanded_query": expanded_query[:200] if expanded_query else None,
                "chunks_retrieved": chunks_retrieved,
                "chunks_reranked": chunks_reranked,
                "llm_model": llm_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
                "success": success,
                "error": error,
                "session_id": session_id,
                "source_names": source_names or []
            }
            self.recent_requests.append(request_data)
            
            # Track session
            if session_id:
                if session_id not in self.active_sessions:
                    self.active_sessions[session_id] = {
                        "created_at": datetime.utcnow().isoformat(),
                        "query_count": 0,
                        "last_activity": datetime.utcnow().isoformat()
                    }
                self.active_sessions[session_id]["query_count"] += 1
                self.active_sessions[session_id]["last_activity"] = datetime.utcnow().isoformat()
            
            # Add to memory
            if response_text:
                self.memory.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "query": query_text[:200],
                    "response": response_text,
                    "session_id": session_id,
                    "llm_model": llm_model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "source_names": source_names or []
                })
            
            # Add failed requests to graveyard
            if not success:
                self.graveyard.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "query": query_text[:200],
                    "error": error,
                    "session_id": session_id
                })
    
    def record_cache_hit(self):
        """Record a cache hit."""
        with self.lock:
            self.cache_hits += 1
    
    def record_cache_miss(self):
        """Record a cache miss."""
        with self.lock:
            self.cache_misses += 1
    
    def update_api_status(self, service: str, status: str):
        """Update API status."""
        with self.lock:
            self.api_status[service] = status
    
    def update_rag_settings(self, rag_enabled: Optional[bool] = None, 
                           query_expansion_enabled: Optional[bool] = None,
                           reranking_enabled: Optional[bool] = None,
                           hybrid_retrieval_enabled: Optional[bool] = None):
        """Update RAG settings."""
        with self.lock:
            if rag_enabled is not None:
                self.rag_settings["rag_enabled"] = rag_enabled
            if query_expansion_enabled is not None:
                self.rag_settings["query_expansion_enabled"] = query_expansion_enabled
            if reranking_enabled is not None:
                self.rag_settings["reranking_enabled"] = reranking_enabled
            if hybrid_retrieval_enabled is not None:
                self.rag_settings["hybrid_retrieval_enabled"] = hybrid_retrieval_enabled
    
    def update_model_settings(self, mistral_enabled: Optional[bool] = None,
                             openai_enabled: Optional[bool] = None):
        """Update model settings."""
        with self.lock:
            if mistral_enabled is not None:
                self.model_settings["mistral_enabled"] = mistral_enabled
            if openai_enabled is not None:
                self.model_settings["openai_enabled"] = openai_enabled
    
    def update_resources(self, total_chunks: Optional[int] = None,
                        total_files: Optional[int] = None,
                        file_types: Optional[Dict] = None,
                        kb_source_names: Optional[Dict] = None):
        """Update resources information."""
        with self.lock:
            if total_chunks is not None:
                self.resources["total_chunks"] = total_chunks
            if total_files is not None:
                self.resources["total_files"] = total_files
            if file_types is not None:
                self.resources["file_types"] = file_types
            if kb_source_names is not None:
                self.resources["kb_source_names"] = kb_source_names
    
    def get_metrics(self) -> Dict:
        """Get all current metrics."""
        with self.lock:
            # Calculate averages
            latencies = [r["latency_ms"] for r in self.latency_history]
            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            
            # Calculate token metrics
            token_history_list = list(self.token_history)
            total_tokens = sum(t.get("prompt_tokens", 0) + t.get("completion_tokens", 0) for t in token_history_list)
            tokens_per_second = 0
            if token_history_list and latencies:
                total_time = sum(latencies) / 1000.0  # Convert to seconds
                if total_time > 0:
                    tokens_per_second = total_tokens / total_time
            
            # Cache hit rate
            total_cache_requests = self.cache_hits + self.cache_misses
            cache_hit_rate = (self.cache_hits / total_cache_requests) if total_cache_requests > 0 else 0
            
            # Success rate
            success_rate = (self.requests_success / self.requests_total) if self.requests_total > 0 else 0
            
            return {
                "requests": {
                    "total": self.requests_total,
                    "success": self.requests_success,
                    "failed": self.requests_failed,
                    "success_rate": success_rate
                },
                "pipeline": {
                    "query_expansions": self.query_expansions,
                    "retrievals": self.retrievals,
                    "rerankings": self.rerankings,
                    "llm_calls": self.llm_calls
                },
                "performance": {
                    "average_latency_ms": avg_latency,
                    "latency_history": list(self.latency_history),
                    "token_history": list(self.token_history),
                    "total_tokens": total_tokens,
                    "tokens_per_second": tokens_per_second
                },
                "cache": {
                    "hits": self.cache_hits,
                    "misses": self.cache_misses,
                    "hit_rate": cache_hit_rate
                },
                "api_status": self.api_status.copy(),
                "rag_settings": self.rag_settings.copy(),
                "model_settings": self.model_settings.copy(),
                "resources": self.resources.copy(),
                "active_sessions": dict(self.active_sessions),
                "memory": list(self.memory),
                "graveyard": list(self.graveyard),
                "recent_requests": list(self.recent_requests),
                "query_expansion_history": list(self.query_expansion_history),
                "retrieval_history": list(self.retrieval_history),
                "reranking_history": list(self.reranking_history)
            }

# Global monitoring instance
monitoring = MonitoringService()

