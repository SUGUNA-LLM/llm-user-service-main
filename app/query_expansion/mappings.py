"""
Comprehensive Mapping Data for Query Expansion
Includes: Sections, Chapters, Forms, Acronyms, Legal Aliases
"""
import re
from typing import Dict, List, Tuple, Optional

# --------------------------------------------------
# Section Mappings (GST Act Sections with Descriptions)
# --------------------------------------------------
SECTION_MAPPINGS = {
    "section 2": {
        "title": "Definitions",
        "aliases": ["definitions", "meaning", "interpretation"],
        "keywords": ["definition", "define", "meaning", "interpretation", "term"],
        "related_sections": ["section 7", "section 9"]
    },
    "section 7": {
        "title": "Scope of Supply",
        "aliases": ["scope of supply", "supply definition", "what is supply"],
        "keywords": ["supply", "scope", "taxable supply", "supply definition"],
        "related_sections": ["section 9", "section 12", "section 13"]
    },
    "section 9": {
        "title": "Levy and Collection",
        "aliases": ["levy", "collection", "tax levy", "gst levy"],
        "keywords": ["levy", "collection", "tax", "rate", "applicable rate"],
        "related_sections": ["section 7", "section 15", "section 16"]
    },
    "section 10": {
        "title": "Composition Scheme",
        "aliases": ["composition", "composition scheme", "compounding"],
        "keywords": ["composition", "compounding", "composition levy", "composite scheme"],
        "related_sections": ["section 9", "section 16"]
    },
    "section 12": {
        "title": "Time of Supply of Goods",
        "aliases": ["time of supply", "tax point goods", "when to pay tax goods"],
        "keywords": ["time of supply", "tax point", "when", "due date", "goods"],
        "related_sections": ["section 13", "section 7"]
    },
    "section 13": {
        "title": "Time of Supply of Services",
        "aliases": ["time of supply services", "tax point services", "when to pay tax services"],
        "keywords": ["time of supply", "tax point", "when", "due date", "services"],
        "related_sections": ["section 12", "section 7"]
    },
    "section 15": {
        "title": "Value of Taxable Supply",
        "aliases": ["value of supply", "taxable value", "transaction value"],
        "keywords": ["value", "taxable value", "transaction value", "assessable value"],
        "related_sections": ["section 9", "section 16"]
    },
    "section 16": {
        "title": "Eligibility and Conditions for taking ITC",
        "aliases": ["itc eligibility", "input tax credit", "itc conditions"],
        "keywords": ["itc", "input tax credit", "credit", "eligibility", "conditions"],
        "related_sections": ["section 17", "section 18", "section 19"]
    },
    "section 17": {
        "title": "Apportionment of Credit and Blocked Credits",
        "aliases": ["blocked credit", "apportionment", "credit restriction"],
        "keywords": ["blocked credit", "apportionment", "restriction", "ineligible credit"],
        "related_sections": ["section 16", "section 18"]
    },
    "section 18": {
        "title": "Availability of Credit in Special Circumstances",
        "aliases": ["special circumstances", "credit availability", "transitional credit"],
        "keywords": ["transitional credit", "special circumstances", "credit availability"],
        "related_sections": ["section 16", "section 19"]
    },
    "section 22": {
        "title": "Persons Liable for Registration",
        "aliases": ["registration liability", "who should register", "mandatory registration"],
        "keywords": ["registration", "liable", "mandatory", "compulsory", "threshold"],
        "related_sections": ["section 23", "section 24"]
    },
    "section 23": {
        "title": "Persons Not Liable for Registration",
        "aliases": ["exemption registration", "not required to register", "exempt persons"],
        "keywords": ["exemption", "not liable", "exempt", "not required"],
        "related_sections": ["section 22", "section 24"]
    },
    "section 24": {
        "title": "Compulsory Registration",
        "aliases": ["compulsory registration", "mandatory registration", "must register"],
        "keywords": ["compulsory", "mandatory", "must register", "required"],
        "related_sections": ["section 22", "section 23"]
    },
    "section 29": {
        "title": "Cancellation of Registration",
        "aliases": ["cancellation", "surrender", "revocation"],
        "keywords": ["cancellation", "surrender", "revocation", "cancel registration"],
        "related_sections": ["section 22", "section 30"]
    },
    "section 30": {
        "title": "Revocation of Cancellation",
        "aliases": ["revocation", "restore registration", "re-activate"],
        "keywords": ["revocation", "restore", "re-activate", "revoke cancellation"],
        "related_sections": ["section 29"]
    },
    "section 37": {
        "title": "Furnishing Details of Outward Supplies",
        "aliases": ["gstr-1", "outward supplies", "sales return"],
        "keywords": ["gstr-1", "outward supplies", "sales", "furnish details"],
        "related_sections": ["section 38", "section 39"]
    },
    "section 38": {
        "title": "Furnishing Details of Inward Supplies",
        "aliases": ["gstr-2", "inward supplies", "purchase return"],
        "keywords": ["gstr-2", "inward supplies", "purchase", "furnish details"],
        "related_sections": ["section 37", "section 39"]
    },
    "section 39": {
        "title": "Furnishing of Returns",
        "aliases": ["gstr-3b", "monthly return", "summary return"],
        "keywords": ["gstr-3b", "return", "monthly return", "summary return", "filing"],
        "related_sections": ["section 37", "section 38"]
    },
    "section 54": {
        "title": "Refund",
        "aliases": ["refund", "tax refund", "refund claim"],
        "keywords": ["refund", "refund claim", "reimbursement", "claim refund"],
        "related_sections": ["section 16", "section 50"]
    },
    "section 73": {
        "title": "Determination of Tax Not Paid or Short Paid",
        "aliases": ["demand", "tax demand", "short payment", "non-payment"],
        "keywords": ["demand", "tax demand", "short paid", "non-payment", "determination"],
        "related_sections": ["section 74", "section 75"]
    },
    "section 74": {
        "title": "Determination of Tax Not Paid or Short Paid (Fraud)",
        "aliases": ["fraud", "suppression", "willful misstatement", "penalty fraud"],
        "keywords": ["fraud", "suppression", "willful misstatement", "penalty", "fraudulent"],
        "related_sections": ["section 73", "section 75"]
    },
    "section 75": {
        "title": "General Provisions Relating to Determination of Tax",
        "aliases": ["general provisions", "determination", "adjudication"],
        "keywords": ["general provisions", "determination", "adjudication", "order"],
        "related_sections": ["section 73", "section 74"]
    },
    "section 107": {
        "title": "Appeals to Appellate Authority",
        "aliases": ["appeal", "appellate authority", "first appeal"],
        "keywords": ["appeal", "appellate", "first appeal", "objection"],
        "related_sections": ["section 112"]
    },
    "section 112": {
        "title": "Appeals to Appellate Tribunal",
        "aliases": ["tribunal", "appellate tribunal", "second appeal"],
        "keywords": ["tribunal", "appellate tribunal", "second appeal"],
        "related_sections": ["section 107"]
    },
    "section 122": {
        "title": "Penalty for Certain Offences",
        "aliases": ["penalty", "offences", "penalty for offences"],
        "keywords": ["penalty", "offences", "violation", "punishment"],
        "related_sections": ["section 73", "section 74"]
    },
    "section 129": {
        "title": "Detention, Seizure and Release of Goods",
        "aliases": ["detention", "seizure", "release", "goods detention"],
        "keywords": ["detention", "seizure", "release", "goods", "e-way bill"],
        "related_sections": ["section 130"]
    },
    "section 130": {
        "title": "Confiscation of Goods",
        "aliases": ["confiscation", "confiscate goods", "seizure"],
        "keywords": ["confiscation", "confiscate", "seizure", "goods"],
        "related_sections": ["section 129"]
    }
}

# --------------------------------------------------
# Chapter Mappings (GST Act Chapters)
# --------------------------------------------------
CHAPTER_MAPPINGS = {
    "chapter i": {
        "title": "Preliminary",
        "sections": ["section 1", "section 2"],
        "keywords": ["preliminary", "definitions", "commencement", "extent"]
    },
    "chapter ii": {
        "title": "Administration",
        "sections": ["section 3", "section 4", "section 5", "section 6"],
        "keywords": ["administration", "officers", "jurisdiction", "powers"]
    },
    "chapter iii": {
        "title": "Levy and Collection of Tax",
        "sections": ["section 7", "section 8", "section 9", "section 10", "section 11"],
        "keywords": ["levy", "collection", "tax", "rate", "composition"]
    },
    "chapter iv": {
        "title": "Time and Value of Supply",
        "sections": ["section 12", "section 13", "section 14", "section 15"],
        "keywords": ["time of supply", "value", "taxable value", "transaction value"]
    },
    "chapter v": {
        "title": "Input Tax Credit",
        "sections": ["section 16", "section 17", "section 18", "section 19", "section 20", "section 21"],
        "keywords": ["itc", "input tax credit", "credit", "eligibility", "blocked credit"]
    },
    "chapter vi": {
        "title": "Registration",
        "sections": ["section 22", "section 23", "section 24", "section 25", "section 26", "section 27", "section 28", "section 29", "section 30"],
        "keywords": ["registration", "gstin", "liable", "compulsory", "cancellation"]
    },
    "chapter ix": {
        "title": "Returns",
        "sections": ["section 37", "section 38", "section 39", "section 40", "section 41", "section 42", "section 43", "section 44", "section 45", "section 46", "section 47", "section 48", "section 49", "section 50", "section 51", "section 52"],
        "keywords": ["returns", "filing", "gstr-1", "gstr-2", "gstr-3b", "gstr-9", "annual return"]
    },
    "chapter xi": {
        "title": "Refunds",
        "sections": ["section 54", "section 55", "section 56", "section 57", "section 58", "section 59"],
        "keywords": ["refund", "refund claim", "reimbursement", "export refund"]
    },
    "chapter xv": {
        "title": "Demands and Recovery",
        "sections": ["section 73", "section 74", "section 75", "section 76", "section 77", "section 78", "section 79", "section 80", "section 81", "section 82", "section 83", "section 84"],
        "keywords": ["demand", "recovery", "tax demand", "short payment", "fraud", "penalty"]
    },
    "chapter xviii": {
        "title": "Appeals and Revision",
        "sections": ["section 107", "section 108", "section 109", "section 110", "section 111", "section 112", "section 113", "section 114", "section 115", "section 116", "section 117", "section 118", "section 119", "section 120", "section 121"],
        "keywords": ["appeal", "revision", "appellate authority", "tribunal"]
    },
    "chapter xix": {
        "title": "Offences and Penalties",
        "sections": ["section 122", "section 123", "section 124", "section 125", "section 126", "section 127", "section 128", "section 129", "section 130", "section 131", "section 132", "section 133", "section 134"],
        "keywords": ["penalty", "offences", "punishment", "detention", "seizure", "confiscation"]
    }
}

# --------------------------------------------------
# Form Mappings (GST Forms with Descriptions)
# --------------------------------------------------
FORM_MAPPINGS = {
    "gst reg-01": {
        "title": "Application for Registration",
        "aliases": ["registration application", "new registration", "gst registration form"],
        "keywords": ["registration", "new registration", "apply", "application"],
        "related_forms": ["gst reg-06", "gst reg-07"]
    },
    "gst reg-06": {
        "title": "Registration Certificate",
        "aliases": ["registration certificate", "gst certificate", "gstin certificate"],
        "keywords": ["certificate", "registration certificate", "gstin"],
        "related_forms": ["gst reg-01", "gst reg-07"]
    },
    "gst reg-07": {
        "title": "Show Cause Notice for Cancellation",
        "aliases": ["cancellation notice", "scn cancellation", "show cause"],
        "keywords": ["cancellation", "notice", "show cause", "scn"],
        "related_forms": ["gst reg-01", "gst reg-16", "gst reg-17"]
    },
    "gst reg-16": {
        "title": "Application for Cancellation",
        "aliases": ["cancellation application", "surrender", "cancel registration"],
        "keywords": ["cancellation", "surrender", "cancel", "application"],
        "related_forms": ["gst reg-07", "gst reg-17"]
    },
    "gst reg-17": {
        "title": "Order for Cancellation",
        "aliases": ["cancellation order", "order", "cancellation approved"],
        "keywords": ["order", "cancellation order", "approved"],
        "related_forms": ["gst reg-16"]
    },
    "gst drc-01": {
        "title": "Show Cause Notice for Demand",
        "aliases": ["demand notice", "scn demand", "tax demand notice"],
        "keywords": ["demand", "notice", "scn", "show cause", "tax demand"],
        "related_forms": ["gst drc-03", "gst drc-07"]
    },
    "gst drc-03": {
        "title": "Reply to Show Cause Notice",
        "aliases": ["reply", "response", "reply to scn", "defense"],
        "keywords": ["reply", "response", "defense", "reply to notice"],
        "related_forms": ["gst drc-01", "gst drc-07"]
    },
    "gst drc-07": {
        "title": "Order for Demand",
        "aliases": ["demand order", "order", "adjudication order"],
        "keywords": ["order", "demand order", "adjudication"],
        "related_forms": ["gst drc-01", "gst drc-03"]
    },
    "gst drc-20": {
        "title": "Intimation of Payment",
        "aliases": ["payment intimation", "payment made", "payment confirmation"],
        "keywords": ["payment", "intimation", "payment made", "confirmation"],
        "related_forms": ["gst drc-01", "gst drc-07"]
    },
    "gst asmt-10": {
        "title": "Provisional Assessment",
        "aliases": ["provisional assessment", "provisional", "assessment"],
        "keywords": ["assessment", "provisional", "provisional assessment"],
        "related_forms": ["gst asmt-11", "gst asmt-14"]
    },
    "gst asmt-11": {
        "title": "Self-Assessment",
        "aliases": ["self assessment", "self-assessed", "assessment"],
        "keywords": ["self assessment", "assessment", "self-assessed"],
        "related_forms": ["gst asmt-10", "gst asmt-14"]
    },
    "gst asmt-14": {
        "title": "Assessment Order",
        "aliases": ["assessment order", "order", "final assessment"],
        "keywords": ["order", "assessment order", "final assessment"],
        "related_forms": ["gst asmt-10", "gst asmt-11"]
    },
    "gst pmt-06": {
        "title": "Challan for Payment",
        "aliases": ["challan", "payment challan", "gst payment"],
        "keywords": ["challan", "payment", "gst payment", "deposit"],
        "related_forms": ["gst pmt-09"]
    },
    "gst pmt-09": {
        "title": "Payment Confirmation",
        "aliases": ["payment confirmation", "payment receipt", "confirmation"],
        "keywords": ["confirmation", "receipt", "payment confirmation"],
        "related_forms": ["gst pmt-06"]
    },
    "gst rfd-01": {
        "title": "Application for Refund",
        "aliases": ["refund application", "refund claim", "claim refund"],
        "keywords": ["refund", "refund claim", "application", "claim"],
        "related_forms": ["gst rfd-10", "gst rfd-11"]
    },
    "gst rfd-10": {
        "title": "Refund Order",
        "aliases": ["refund order", "order", "refund approved"],
        "keywords": ["order", "refund order", "approved", "sanction"],
        "related_forms": ["gst rfd-01", "gst rfd-11"]
    },
    "gst rfd-11": {
        "title": "Payment Advice",
        "aliases": ["payment advice", "advice", "refund payment"],
        "keywords": ["advice", "payment advice", "refund payment"],
        "related_forms": ["gst rfd-01", "gst rfd-10"]
    },
    "gst apl-01": {
        "title": "Appeal to Appellate Authority",
        "aliases": ["appeal", "first appeal", "appellate authority"],
        "keywords": ["appeal", "first appeal", "appellate", "objection"],
        "related_forms": ["gst apl-05"]
    },
    "gst apl-05": {
        "title": "Appeal to Appellate Tribunal",
        "aliases": ["tribunal appeal", "second appeal", "tribunal"],
        "keywords": ["tribunal", "second appeal", "appellate tribunal"],
        "related_forms": ["gst apl-01"]
    }
}

# --------------------------------------------------
# Acronym Expansion Dictionary
# --------------------------------------------------
ACRONYM_EXPANSIONS = {
    # GST Acronyms
    "gst": "goods and services tax",
    "cgst": "central goods and services tax",
    "sgst": "state goods and services tax",
    "igst": "integrated goods and services tax",
    "utgst": "union territory goods and services tax",
    "gstin": "gst identification number",
    "itc": "input tax credit",
    "rcm": "reverse charge mechanism",
    "scn": "show cause notice",
    "tds": "tax deducted at source",
    "tcs": "tax collected at source",
    "hsn": "harmonized system nomenclature",
    "sac": "services accounting code",
    "irn": "invoice reference number",
    "ewb": "e-way bill",
    "isd": "input service distributor",
    "nri": "non-resident indian",
    "dn": "debit note",
    "cn": "credit note",
    "rfd": "refund",
    "drc": "demand and recovery certificate",
    "asmt": "assessment",
    "pmt": "payment",
    "apl": "appeal",
    "reg": "registration",
    
    # Return Forms
    "gstr-1": "gst return form 1 - outward supplies",
    "gstr-2": "gst return form 2 - inward supplies",
    "gstr-2a": "gst return form 2a - auto-populated itc",
    "gstr-2b": "gst return form 2b - static itc statement",
    "gstr-3b": "gst return form 3b - monthly summary return",
    "gstr-4": "gst return form 4 - composition return",
    "gstr-5": "gst return form 5 - non-resident return",
    "gstr-6": "gst return form 6 - isd return",
    "gstr-7": "gst return form 7 - tds return",
    "gstr-8": "gst return form 8 - tcs return",
    "gstr-9": "gst return form 9 - annual return",
    "gstr-9a": "gst return form 9a - composition annual return",
    "gstr-9c": "gst return form 9c - reconciliation statement",
    "gstr-10": "gst return form 10 - final return",
    "gstr-11": "gst return form 11 - uid return",
    
    # Legal Terms
    "vat": "value added tax",
    "tin": "tax identification number",
    "pan": "permanent account number",
    "aadhaar": "aadhaar number",
    "cst": "central sales tax",
    "excise": "central excise duty",
    "service tax": "service tax",
    "customs": "customs duty"
}

# --------------------------------------------------
# Legal Aliases (Alternative Legal Terms)
# --------------------------------------------------
LEGAL_ALIASES = {
    # Tax Terms
    "goods and services tax": ["gst", "vat", "value added tax", "goods & services tax"],
    "value added tax": ["vat", "gst", "goods and services tax"],
    "input tax credit": ["itc", "tax credit", "input credit", "credit of input tax"],
    "reverse charge mechanism": ["rcm", "reverse charge", "reverse charge basis"],
    "composition scheme": ["composition", "composite scheme", "composition levy", "compounding"],
    
    # Registration Terms
    "registration": ["gst registration", "register under gst", "enrollment", "enrolment"],
    "cancellation": ["gst cancellation", "registration cancellation", "surrender", "revocation"],
    "amendment": ["modification", "change", "update", "revision", "alteration"],
    
    # Return Terms
    "return": ["gst return", "return filing", "filing", "submission", "lodging"],
    "filing": ["return filing", "submission", "lodging", "furnishing"],
    "outward supplies": ["sales", "supplies made", "output supplies", "gstr-1"],
    "inward supplies": ["purchases", "supplies received", "input supplies", "gstr-2"],
    
    # Assessment Terms
    "assessment": ["tax assessment", "determination", "adjudication", "evaluation"],
    "demand": ["tax demand", "recovery", "demand order", "notice of demand"],
    "show cause notice": ["scn", "showcause", "show cause memo", "notice"],
    "adjudication": ["adjudication order", "determination order", "assessment order"],
    
    # Refund Terms
    "refund": ["tax refund", "reimbursement", "refund claim", "claim refund"],
    "reimbursement": ["refund", "repayment", "return of money"],
    
    # Appeal Terms
    "appeal": ["objection", "revision", "appellate proceedings", "challenge"],
    "appellate authority": ["first appellate authority", "appellate officer", "appellate"],
    "appellate tribunal": ["tribunal", "gst tribunal", "second appellate authority"],
    
    # Penalty Terms
    "penalty": ["fine", "punishment", "consequences", "sanction"],
    "offence": ["violation", "breach", "infringement", "non-compliance"],
    
    # Document Terms
    "invoice": ["bill", "tax invoice", "commercial invoice", "sale invoice"],
    "tax invoice": ["invoice", "bill", "commercial invoice"],
    "e-invoice": ["electronic invoice", "e-invoicing", "irn invoice"],
    "e-way bill": ["eway bill", "ewb", "electronic waybill", "e-waybill"],
    
    # Supply Terms
    "supply": ["taxable supply", "provision", "furnishing", "delivery"],
    "taxable supply": ["supply", "chargeable supply", "liable supply"],
    "exempt supply": ["exempt", "exempted supply", "zero rated", "nil rated"],
    
    # Time Terms
    "time of supply": ["tax point", "point of taxation", "when to pay tax"],
    "place of supply": ["location of supply", "situs of supply", "where"],
    
    # Value Terms
    "taxable value": ["transaction value", "assessable value", "value of supply"],
    "transaction value": ["taxable value", "assessable value", "price"],
    
    # Credit Terms
    "blocked credit": ["ineligible credit", "restricted credit", "credit restriction"],
    "eligible credit": ["available credit", "entitled credit", "qualifying credit"]
}

# --------------------------------------------------
# Helper Functions
# --------------------------------------------------
def get_section_info(section: str) -> Optional[Dict]:
    """Get information about a GST section."""
    section_lower = section.lower().strip()
    # Normalize section format
    if not section_lower.startswith("section "):
        section_lower = f"section {section_lower.replace('section', '').strip()}"
    return SECTION_MAPPINGS.get(section_lower)

def get_chapter_info(chapter: str) -> Optional[Dict]:
    """Get information about a GST chapter."""
    chapter_lower = chapter.lower().strip()
    # Normalize chapter format
    if not chapter_lower.startswith("chapter "):
        chapter_lower = f"chapter {chapter_lower.replace('chapter', '').strip()}"
    return CHAPTER_MAPPINGS.get(chapter_lower)

def get_form_info(form: str) -> Optional[Dict]:
    """Get information about a GST form."""
    form_lower = form.lower().strip()
    # Try exact match first
    if form_lower in FORM_MAPPINGS:
        return FORM_MAPPINGS[form_lower]
    # Try partial match
    for form_key, form_data in FORM_MAPPINGS.items():
        if form_key in form_lower or form_lower in form_key:
            return form_data
    return None

def expand_acronym(acronym: str) -> Optional[str]:
    """Expand an acronym to its full form."""
    acronym_upper = acronym.upper().strip()
    return ACRONYM_EXPANSIONS.get(acronym_upper) or ACRONYM_EXPANSIONS.get(acronym.lower().strip())

def get_legal_aliases(term: str) -> List[str]:
    """Get legal aliases for a term."""
    term_lower = term.lower().strip()
    return LEGAL_ALIASES.get(term_lower, [])

def find_sections_in_query(query: str) -> List[str]:
    """Find all section references in a query."""
    sections = []
    # Pattern for "section X" or "sec X" or "s. X"
    patterns = [
        r'section\s+(\d+)',
        r'sec\s+(\d+)',
        r's\.\s*(\d+)',
        r'section\s+(\d+[a-z]?)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, query, re.IGNORECASE)
        for match in matches:
            section = f"section {match}"
            if section not in sections:
                sections.append(section)
    return sections

def find_forms_in_query(query: str) -> List[str]:
    """Find all form references in a query."""
    forms = []
    # Pattern for GST forms
    patterns = [
        r'gst\s*(reg|drc|asmt|pmt|rfd|apl)[-\s]?(\d+)',
        r'form\s+(reg|drc|asmt|pmt|rfd|apl)[-\s]?(\d+)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, query, re.IGNORECASE)
        for match in matches:
            form = f"gst {match[0]}-{match[1]}"
            if form not in forms:
                forms.append(form)
    return forms

def find_acronyms_in_query(query: str) -> List[str]:
    """Find all acronyms in a query."""
    acronyms = []
    words = query.upper().split()
    for word in words:
        # Check if word is an acronym (all caps, 2-10 chars, mostly letters)
        if len(word) >= 2 and len(word) <= 10 and word.isalpha() and word in ACRONYM_EXPANSIONS:
            if word not in acronyms:
                acronyms.append(word)
    return acronyms

