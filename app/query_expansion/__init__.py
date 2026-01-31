"""
Query Expansion Module
Comprehensive query expansion with:
- Synonyms
- Legal aliases
- Section mapping
- Chapter mapping
- Form mapping
- Acronym expansion
"""

# Export main expansion function
from app.query_expansion.tax_vocabulary import expand_query

# Export mapping functions
try:
    from app.query_expansion.mappings import (
        get_section_info,
        get_chapter_info,
        get_form_info,
        expand_acronym,
        get_legal_aliases,
        find_sections_in_query,
        find_forms_in_query,
        find_acronyms_in_query,
        SECTION_MAPPINGS,
        CHAPTER_MAPPINGS,
        FORM_MAPPINGS,
        ACRONYM_EXPANSIONS,
        LEGAL_ALIASES
    )
except ImportError:
    # Mappings module not available
    pass

__all__ = [
    'expand_query',
    'get_section_info',
    'get_chapter_info',
    'get_form_info',
    'expand_acronym',
    'get_legal_aliases',
    'find_sections_in_query',
    'find_forms_in_query',
    'find_acronyms_in_query',
    'SECTION_MAPPINGS',
    'CHAPTER_MAPPINGS',
    'FORM_MAPPINGS',
    'ACRONYM_EXPANSIONS',
    'LEGAL_ALIASES'
]

