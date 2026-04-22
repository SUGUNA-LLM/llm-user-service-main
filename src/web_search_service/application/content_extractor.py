import re
from typing import Dict, List, Optional

import httpx

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
    )
}
TIMEOUT = 8
MAX_CHARS = 2000


def extract_text_from_url(url: str) -> Optional[str]:
    """
    Fetch URL and extract clean text.
    Returns None if failed.
    """
    try:
        response = httpx.get(
            url, headers=HEADERS, timeout=TIMEOUT, follow_redirects=True
        )
        if response.status_code != 200:
            return None

        html = response.text

        html = re.sub(
            r"<script[^>]*>.*?</script>",
            "",
            html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        html = re.sub(
            r"<style[^>]*>.*?</style>",
            "",
            html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        html = re.sub(
            r"<nav[^>]*>.*?</nav>",
            "",
            html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        html = re.sub(
            r"<footer[^>]*>.*?</footer>",
            "",
            html,
            flags=re.DOTALL | re.IGNORECASE,
        )

        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()

        return text[:MAX_CHARS]
    except Exception:
        return None


def extract_from_urls(urls: List[str]) -> Dict[str, str]:
    """
    Extract text from multiple URLs (sequential; max 5).
    Returns: {url: extracted_text}
    """
    results: Dict[str, str] = {}
    for url in urls[:5]:
        text = extract_text_from_url(url)
        if text:
            results[url] = text
    return results
