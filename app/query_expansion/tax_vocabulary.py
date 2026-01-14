from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import re
import logging

# --------------------------------------------------
# Logging
# --------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------
app = FastAPI(
    title="Tax Query Expansion Service",
    description="GST & Tax Query Expansion API",
    version="1.0.0"
)

# --------------------------------------------------
# Domain Data
# --------------------------------------------------
TAX_SYNONYMS = {
    "gst": ["goods and services tax", "vat", "value added tax"],
    "itc": ["input tax credit", "tax credit", "input credit"],
    "reverse charge": ["rcm", "reverse charge mechanism"],
    "rcm": ["reverse charge", "reverse charge mechanism"],
    "composition scheme": ["composition", "composite scheme"],
    "registration": ["gst registration", "register under gst"],
    "filing": ["gst return", "return filing"],
    "section 16": ["itc eligibility", "input tax credit conditions"],
    "cgst": ["central gst", "central goods and services tax"],
    "sgst": ["state gst", "state goods and services tax"],
    "igst": ["integrated gst", "integrated goods and services tax"],
    "invoice": ["bill", "tax invoice"],
    "supplier": ["vendor", "seller"],
    "recipient": ["buyer", "customer"],
    "gstr-1": ["outward supply return"],
    "gstr-3b": ["monthly summary return"],
    "gstr-9": ["annual return"],
}

QUERY_EXPANSION_PATTERNS = {
    "what is": ["define", "explain"],
    "how to": ["procedure for", "process of"],
    "conditions": ["requirements", "eligibility"],
    "calculate": ["computation", "calculation"],
    "due date": ["deadline", "last date"],
}

# --------------------------------------------------
# Models
# --------------------------------------------------
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    original_query: str
    expanded_query: str
    keywords: List[str]

# --------------------------------------------------
# Utility Functions
# --------------------------------------------------
def safe_replace(text: str, target: str, replacement: str) -> str:
    """
    Replace full word only (gst ≠ gstin)
    """
    pattern = r"\b" + re.escape(target) + r"\b"
    return re.sub(pattern, replacement, text, flags=re.IGNORECASE)

def expand_query(query: str) -> str:
    """
    Main expansion logic
    """
    if not query or not query.strip():
        return query

    original_query = query
    query_lower = query.lower()
    expansions = set()

    # Synonym expansion
    for term, synonyms in TAX_SYNONYMS.items():
        if re.search(r"\b" + re.escape(term) + r"\b", query_lower):
            for syn in synonyms:
                expanded = safe_replace(query_lower, term, syn)
                expansions.add(expanded)

    # Pattern expansion
    for pattern, alternatives in QUERY_EXPANSION_PATTERNS.items():
        if pattern in query_lower:
            for alt in alternatives:
                expansions.add(query_lower.replace(pattern, alt))

    if not expansions:
        return original_query

    return original_query + " | " + " | ".join(expansions)

def get_keywords(query: str) -> List[str]:
    """
    Extract domain keywords
    """
    query_lower = query.lower()
    keywords = set()

    for term, synonyms in TAX_SYNONYMS.items():
        if re.search(r"\b" + re.escape(term) + r"\b", query_lower):
            keywords.add(term)
            for syn in synonyms[:2]:
                keywords.add(syn)

    if not keywords:
        keywords.update(query_lower.split())

    return list(keywords)

# --------------------------------------------------
# API Endpoint
# --------------------------------------------------
@app.post("/expand", response_model=QueryResponse)
def expand_query_api(req: QueryRequest):
    logger.info(f"Received query: {req.query}")

    expanded = expand_query(req.query)
    keywords = get_keywords(req.query)

    logger.info("Expansion completed")

    return QueryResponse(
        original_query=req.query,
        expanded_query=expanded,
        keywords=keywords
    )
