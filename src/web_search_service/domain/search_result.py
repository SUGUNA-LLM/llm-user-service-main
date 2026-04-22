from dataclasses import dataclass
from typing import List


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    content: str
    domain: str
    relevance: float = 0.0


@dataclass
class WebSearchResponse:
    query: str
    results: List[SearchResult]
    search_used: bool
    reason: str
    total_found: int = 0
    search_tokens: int = 0
