from __future__ import annotations

from enum import Enum


class ChatCategory(str, Enum):
    GST = "GST"
    INCOME_TAX = "INCOME_TAX"
    TDS = "TDS"
    ROC = "ROC"
    GENERAL = "GENERAL"


def detect_category(question: str) -> str:
    """
    Detect a coarse chat topic category using keyword rules.
    Runs BEFORE retrieval so the category can be stored and later used for routing.
    """
    q = (question or "").lower()

    # GST
    if "gst" in q:
        return ChatCategory.GST.value

    # Income tax
    if ("income tax" in q) or ("itr" in q) or ("tax rebate" in q):
        return ChatCategory.INCOME_TAX.value

    # TDS
    if "tds" in q:
        return ChatCategory.TDS.value

    # ROC
    if ("roc" in q) or ("company filing" in q) or ("roc annual filing" in q):
        return ChatCategory.ROC.value

    return ChatCategory.GENERAL.value


def normalize_category(category: str | None) -> str:
    """
    Normalize/validate incoming category strings from API params.
    Returns GENERAL for unknown values so filtering endpoints stay safe.
    """
    if not category:
        return ChatCategory.GENERAL.value
    c = category.strip().upper()
    try:
        return ChatCategory(c).value
    except Exception:
        return ChatCategory.GENERAL.value

