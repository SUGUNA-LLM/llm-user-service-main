"""
LLM service - Language detection and prompt creation.
"""
import re
import logging

logger = logging.getLogger("fintax")


def clean_markdown_formatting(text: str) -> str:
    """Remove unwanted markdown formatting symbols while preserving bullet points."""
    if not text:
        return text
    
    # Remove markdown headings (###, ##, #)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    
    # Remove markdown bold/italic markers (**text**, __text__, *text*, _text_)
    # But preserve the text content
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove **bold**
    text = re.sub(r'__([^_]+)__', r'\1', text)  # Remove __bold__
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove *italic*
    text = re.sub(r'_([^_]+)_', r'\1', text)  # Remove _italic_
    
    # Remove markdown code blocks (```code```)
    text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)
    text = re.sub(r'`([^`]+)`', r'\1', text)  # Remove inline code
    
    # Remove markdown links [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # Clean up extra whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 newlines
    text = text.strip()
    
    return text


def detect_language(text):
    """Detect if text contains Tamil or other Indian languages"""
    if not text:
        return "english"
    
    # Check for Tamil script (Tamil Unicode range: 0B80-0BFF)
    tamil_pattern = re.compile(r'[\u0B80-\u0BFF]+')
    if tamil_pattern.search(text):
        return "tamil"
    
    # Check for other Indian language scripts if needed
    # Hindi: \u0900-\u097F, Telugu: \u0C00-\u0C7F, etc.
    
    return "english"


def create_prompt(context, question, preferred_language: str = None):
    """Create a comprehensive prompt for the LLM with language detection.

    If `preferred_language` is provided (e.g. 'english' or 'tamil'), it will be
    used to influence the language instructions. Otherwise language is detected
    from the question text as before.
    """
    context = context or "No specific context available."
    question = question or "No question provided."
    
    # Determine language preference: explicit preferred_language overrides detection
    if preferred_language:
        question_lang = preferred_language.lower()
    else:
        # Detect language of the question
        question_lang = detect_language(question)
        # Default to English even if Tamil is detected, unless explicitly requested.
        # This makes English the default response language for backward compatibility.
        if question_lang == "tamil":
            question_lang = "english"
    
    # Language-specific instructions
    if question_lang == "tamil":
        language_instruction = """CRITICAL LANGUAGE REQUIREMENT: The user's question is in Tamil language (தமிழ்). 

YOU MUST:
1. Respond COMPLETELY in Tamil language (தமிழில்)
2. Write your ENTIRE answer using Tamil script
3. Do NOT use English - use ONLY Tamil
4. Provide detailed, comprehensive answers in Tamil
5. Use proper Tamil grammar and vocabulary
6. If technical terms are needed, use Tamil translations with English in parentheses

EXAMPLE OF CORRECT FORMAT:
Question: GST பதிவு வரம்பு என்ன?
Answer: GST பதிவு வரம்பு பற்றிய விவரங்கள்: [தமிழில் முழு பதில்]

START YOUR ANSWER NOW IN TAMIL:"""
    else:
        # Default: respond in English unless Tamil was explicitly requested via preferred_language
        language_instruction = "Respond COMPLETELY in English. If the user explicitly requested Tamil via the 'language' parameter, respond in Tamil instead."

    # Check if context is empty or just placeholder
    has_context = context and context.strip() and context != "No specific context available."
    
    context_instruction = ""
    if not has_context:
        context_instruction = """
IMPORTANT: No specific context was found in the knowledge base for this question. 
You MUST still provide a helpful answer using your general knowledge of Indian taxation, GST, and financial regulations.
Do NOT say you cannot answer - provide the best answer you can based on your knowledge.
"""
    else:
        context_instruction = """
IMPORTANT: If the context above is not directly relevant to the user's question, use your general tax knowledge to answer.
You MUST always provide a response. Never say you cannot answer.
"""

    # Build context section with emphasis
    if has_context:
        context_section = f"""CONTEXT FROM KNOWLEDGE BASE (USE THIS INFORMATION TO ANSWER THE QUESTION):
{context}

IMPORTANT: The context above contains relevant information from the knowledge base. You MUST prioritize and use this information when answering the question. If the context directly answers the question, use it. If the context provides partial information, combine it with your general knowledge to give a complete answer."""
    else:
        context_section = """CONTEXT FROM KNOWLEDGE BASE:
No specific context found in the knowledge base for this question.

IMPORTANT: Since no specific context was found, use your general knowledge of Indian taxation, GST, and financial regulations to provide a comprehensive answer."""
    
    prompt = f"""You are a professional tax assistant specializing in Indian taxation, GST, and financial regulations.

{language_instruction}
{context_instruction}

{context_section}

USER QUESTION:
{question}

INSTRUCTIONS (FOLLOW THESE CAREFULLY):
1. PRIORITIZE CONTEXT: If context from the knowledge base is provided above, you MUST use it as the primary source for your answer. Reference specific details from the context.
2. COMBINE KNOWLEDGE: If the context provides partial information, combine it with your general tax knowledge to give a complete, comprehensive answer.
3. BE SPECIFIC: Provide specific, practical, and actionable advice. Include relevant numbers, percentages, dates, and procedures when available.
4. FORMAT STRUCTURE - USE PLAIN TEXT ONLY (NO MARKDOWN):
   - Start with an introductory paragraph explaining the topic
   - Use numbered sections (1., 2., 3.) for main categories/topics - write them as plain text like "1. Topic Name:"
   - Under each numbered section, use bullet points (-) for sub-items
   - DO NOT use markdown formatting symbols like ###, ##, #, **, __, *, _, `, [], etc.
   - DO NOT use markdown headings (###, ##, #) - use plain numbered sections instead
   - Write in plain text format only
5. FORMATTING RULES:
   - Use simple bullet points with dash (-) for lists
   - Use numbered lists (1., 2., 3.) for main sections
   - Write section titles as plain text (e.g., "1. Types of GST:" not "### 1. Types of GST:")
   - Do NOT use any markdown symbols (#, *, _, `, [], etc.)
6. SHOW CALCULATIONS: If discussing calculations or formulas, show the methodology step-by-step.
7. CRITICAL - ALWAYS RESPOND: You MUST always provide a response. Never say you cannot answer or that you don't have information.
8. CRITICAL - LANGUAGE: Respond COMPLETELY in English by default. If the user explicitly provided a different language (for example, 'tamil'), follow that preference and respond in that language.
9. CRITICAL - NO MARKDOWN: Do NOT use markdown formatting. Write in plain text only. No ###, ##, #, **, __, *, _, `, [], or any other markdown symbols.
10. MINIMUM LENGTH: Your response must be at least 50 words and provide substantial, detailed information.

Now provide your detailed answer in plain text format (no markdown symbols) in the same language as the question:
"""
    return prompt

