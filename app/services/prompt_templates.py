"""
Prompt templates for different query types and scenarios.
"""
from typing import Optional


def get_prompt_template(query_type: Optional[str] = None) -> dict:
    """
    Get prompt template based on query type.
    
    Args:
        query_type: Type of query (e.g., 'definition', 'calculation', 'procedure', 'comparison', 'general')
    
    Returns:
        Dictionary with template components
    """
    templates = {
        "definition": {
            "instruction": """
CRITICAL FORMATTING REQUIREMENTS FOR DEFINITION QUERIES:
1. Start with a clear, concise definition of the term or concept
2. Use **keyword** format to bold the main term being defined
3. Provide context and background information
4. Use bullet points (•) to list key characteristics or features
5. Include relevant examples or use cases
6. Make section titles bold using **Title:** format
""",
            "structure": "definition-focused"
        },
        "calculation": {
            "instruction": """
CRITICAL FORMATTING REQUIREMENTS FOR CALCULATION QUERIES:
1. Clearly state the formula or calculation method using **Formula:** format
2. Break down the calculation step-by-step
3. Use bullet points (•) for each step
4. Bold important numbers, percentages, and key terms using **keyword** format
5. Provide a worked example if applicable
6. Include relevant conditions or exceptions
""",
            "structure": "calculation-focused"
        },
        "procedure": {
            "instruction": """
CRITICAL FORMATTING REQUIREMENTS FOR PROCEDURE QUERIES:
1. List steps in a numbered or bulleted format using • for bullets
2. Bold important action items and key terms using **keyword** format
3. Use **Step X:** format for major steps
4. Include prerequisites, required documents, or conditions
5. Mention timelines, deadlines, or processing times
6. Provide relevant contact information or resources if applicable
""",
            "structure": "procedure-focused"
        },
        "comparison": {
            "instruction": """
CRITICAL FORMATTING REQUIREMENTS FOR COMPARISON QUERIES:
1. Use a clear comparison structure
2. Bold the items being compared using **Item:** format
3. Use bullet points (•) to list differences or similarities
4. Create clear sections for each item being compared
5. Highlight key differences using bold keywords
6. Use tables or structured lists when appropriate
""",
            "structure": "comparison-focused"
        },
        "general": {
            "instruction": """
CRITICAL FORMATTING REQUIREMENTS FOR GENERAL QUERIES:
1. Provide comprehensive information on the topic
2. Use numbered sections (1., 2., 3.) for main categories
3. Use bullet points (•) for sub-items under each section
4. Bold important keywords and technical terms using **keyword** format
5. Make section titles bold using **Title:** format
6. Include relevant examples, dates, percentages, and specific details
""",
            "structure": "general"
        }
    }
    
    return templates.get(query_type, templates["general"])


def detect_query_type(question: str) -> str:
    """
    Detect the type of query based on question content.
    
    Args:
        question: The user's question
    
    Returns:
        Query type string
    """
    question_lower = question.lower()
    
    # Definition queries
    definition_keywords = ["what is", "define", "definition", "meaning", "explain", "what does", "what are"]
    if any(keyword in question_lower for keyword in definition_keywords):
        return "definition"
    
    # Calculation queries
    calculation_keywords = ["calculate", "calculation", "how much", "formula", "compute", "rate", "percentage", "amount"]
    if any(keyword in question_lower for keyword in calculation_keywords):
        return "calculation"
    
    # Procedure queries
    procedure_keywords = ["how to", "procedure", "process", "steps", "method", "way to", "register", "file", "apply"]
    if any(keyword in question_lower for keyword in procedure_keywords):
        return "procedure"
    
    # Comparison queries
    comparison_keywords = ["difference", "compare", "vs", "versus", "between", "different", "similar"]
    if any(keyword in question_lower for keyword in comparison_keywords):
        return "comparison"
    
    # Default to general
    return "general"


def enhance_prompt_with_template(base_prompt: str, question: str, query_type: Optional[str] = None) -> str:
    """
    Enhance the base prompt with template-specific instructions.
    
    Args:
        base_prompt: The base prompt from create_prompt
        question: The user's question
        query_type: Optional query type, will be auto-detected if not provided
    
    Returns:
        Enhanced prompt with template instructions
    """
    if query_type is None:
        query_type = detect_query_type(question)
    
    template = get_prompt_template(query_type)
    template_instruction = template["instruction"]
    
    # Insert template instruction before the final instruction section
    enhanced_prompt = base_prompt.replace(
        "INSTRUCTIONS (FOLLOW THESE CAREFULLY):",
        f"QUERY TYPE: {query_type.upper()}\n{template_instruction}\n\nINSTRUCTIONS (FOLLOW THESE CAREFULLY):"
    )
    
    return enhanced_prompt

