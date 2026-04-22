"""
Serper-backed tax web search: trigger detection, query building, fetch, extract, prompt formatting.
"""

import asyncio
import logging
from typing import List

import httpx

from src.shared.config import settings

from .content_extractor import extract_from_urls
from .query_detector import build_search_query, should_search_web
from ..domain.search_result import SearchResult, WebSearchResponse

logger = logging.getLogger("fintax")

SERPER_URL = "https://google.serper.dev/search"


async def search_tax_web(
    question: str,
    category: str,
    max_results: int = 3,
) -> WebSearchResponse:
    """
    Main web search entrypoint. Returns WebSearchResponse (search may be skipped).
    """
    do_search, reason = should_search_web(question)
    if not do_search:
        return WebSearchResponse(
            query=question or "",
            results=[],
            search_used=False,
            reason=reason,
        )

    key = (settings.SERPER_API_KEY or "").strip()
    if not key:
        return WebSearchResponse(
            query=question or "",
            results=[],
            search_used=False,
            reason="serper_not_configured",
        )

    search_query = build_search_query(question, category)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                SERPER_URL,
                headers={
                    "X-API-KEY": key,
                    "Content-Type": "application/json",
                },
                json={
                    "q": search_query,
                    "num": max_results,
                    "gl": "in",
                    "hl": "en",
                },
            )
            if resp.status_code != 200:
                return WebSearchResponse(
                    query=search_query,
                    results=[],
                    search_used=False,
                    reason=f"search_api_failed: HTTP {resp.status_code}",
                )
            data = resp.json()
    except Exception as e:
        logger.warning("Serper request failed: %s", e, exc_info=True)
        return WebSearchResponse(
            query=search_query,
            results=[],
            search_used=False,
            reason=f"search_api_failed: {e}",
        )

    raw_results: List[dict] = data.get("organic", [])[:max_results]
    if not raw_results:
        return WebSearchResponse(
            query=search_query,
            results=[],
            search_used=False,
            reason="no_results_found",
        )

    urls = [r["link"] for r in raw_results if r.get("link")]
    page_contents = await asyncio.to_thread(extract_from_urls, urls)

    results: List[SearchResult] = []
    for item in raw_results:
        url = item.get("link", "") or ""
        domain = ""
        if url and "://" in url:
            try:
                domain = url.split("/")[2]
            except IndexError:
                domain = ""
        content = page_contents.get(url) or item.get("snippet", "") or ""
        content = content[:1500]

        results.append(
            SearchResult(
                title=item.get("title", "") or "",
                url=url,
                snippet=item.get("snippet", "") or "",
                content=content,
                domain=domain,
            )
        )

    total_chars = sum(len(r.content) for r in results)
    search_tokens = total_chars // 4 if total_chars else 0

    return WebSearchResponse(
        query=search_query,
        results=results,
        search_used=True,
        reason="needs_current_info",
        total_found=len(results),
        search_tokens=search_tokens,
    )


def format_web_results_for_prompt(search_response: WebSearchResponse) -> str:
    """Format web search results for RAG / LLM context."""
    if not search_response.search_used or not search_response.results:
        return ""

    lines: List[str] = [
        "",
        "",
        "=== WEB SEARCH RESULTS (Latest Information) ===",
        f"Search query: {search_response.query}",
        "",
    ]
    for i, result in enumerate(search_response.results, 1):
        lines.append(f"Source {i}: {result.title} ({result.domain})")
        lines.append(f"URL: {result.url}")
        lines.append(f"Content: {result.content}")
        lines.append("")

    lines.append(
        "NOTE: Use the above web results for CURRENT information. "
        "Always cite the source URL in your answer when using web results."
    )
    lines.append("=== END WEB RESULTS ===")
    lines.append("")

    return "\n".join(lines)
