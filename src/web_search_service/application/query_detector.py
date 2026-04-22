"""
Detect whether a user question should trigger tax/GST web search vs KB-only,
and build Serper-optimized queries restricted to trusted domains.
"""

import re
from datetime import date
from typing import Tuple

# Trusted reference domains (documentation / UX; site: filters are in build_search_query)
TAX_SEARCH_DOMAINS = [
    "cbic.gov.in",
    "gst.gov.in",
    "incometaxindia.gov.in",
    "mca.gov.in",
    "sebi.gov.in",
    "rbi.org.in",
    "taxmann.com",
    "taxguru.in",
    "cleartax.in",
    "caclubindia.com",
]

SEARCH_TRIGGER_KEYWORDS = [
    "latest",
    "recent",
    "new",
    "current",
    "updated",
    "2024",
    "2025",
    "2026",
    "this year",
    "last month",
    "this month",
    "today",
    "yesterday",
    "notification",
    "circular",
    "amendment",
    "notification no",
    "circular no",
    "press release",
    "budget 2024",
    "budget 2025",
    "finance act",
    "gst council",
    "gst council meeting",
    "new rate",
    "changed rate",
    "revised rate",
    "rate change",
    "new rule",
    "changed rule",
    "new provision",
    "effective from",
    "w.e.f",
    "with effect from",
    "due date",
    "last date",
    "deadline",
    "extension",
    "extended due date",
]

NO_SEARCH_KEYWORDS = [
    "what is",
    "explain",
    "define",
    "difference between",
    "how to calculate",
    "formula",
    "example",
    "basic",
    "meaning",
    "concept",
    "understand",
    "basics of",
]

TAX_TOPIC_KEYWORDS = [
    "gst",
    "income tax",
    "tds",
    "tcs",
    "itr",
    "roc",
    "cgst",
    "sgst",
    "igst",
    "gstr",
    "itc",
    "pan",
    "gstin",
    "tax",
    "vat",
    "customs",
    "excise",
    "section",
    "rule",
    "form",
    "return",
    "filing",
]


def should_search_web(question: str) -> Tuple[bool, str]:
    """
    Decide if question needs web search.

    Returns:
        (True, "reason") if web search needed
        (False, "reason") if KB search is enough
    """
    q = (question or "").lower().strip()

    is_tax = any(kw in q for kw in TAX_TOPIC_KEYWORDS)
    if not is_tax:
        return False, "not_tax_related"

    is_basic = any(kw in q for kw in NO_SEARCH_KEYWORDS)
    if is_basic:
        return False, "basic_concept_query"

    needs_current = any(kw in q for kw in SEARCH_TRIGGER_KEYWORDS)
    if needs_current:
        return True, "needs_current_info"

    return False, "kb_sufficient"


def build_search_query(question: str, category: str) -> str:
    """
    Build optimized search query for tax topics with site restrictions.
    """
    current_year = date.today().year

    query = (question or "").strip()
    query = re.sub(r"\?", " ", query)

    remove_words = [
        "what is",
        "how to",
        "explain",
        "can you tell me",
        "please",
        "i want to know",
    ]
    for word in remove_words:
        query = re.sub(re.escape(word), "", query, flags=re.IGNORECASE).strip()

    query = re.sub(r"\s+", " ", query).strip()

    has_year = False
    for y in range(2020, current_year + 1):
        if str(y) in query:
            has_year = True
            break
    if not has_year:
        query = f"{query} {current_year}"

    domain_filters = {
        "GST": "site:cbic.gov.in OR site:gst.gov.in OR site:taxguru.in",
        "INCOME_TAX": "site:incometaxindia.gov.in OR site:taxguru.in",
        "TDS": "site:incometaxindia.gov.in OR site:cbic.gov.in",
        "ROC": "site:mca.gov.in OR site:caclubindia.com",
        "GENERAL": "site:cbic.gov.in OR site:gst.gov.in OR site:incometaxindia.gov.in",
    }
    cat = (category or "GENERAL").strip().upper()
    domain_str = domain_filters.get(cat, domain_filters["GENERAL"])

    return f"{query} {domain_str}"
