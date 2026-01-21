"""
LLM service - Language detection and prompt creation.
"""
import re
import logging
from typing import List, Optional

logger = logging.getLogger("fintax")


def clean_markdown_formatting(text: str) -> str:
    """Remove unwanted markdown formatting symbols while preserving bold keywords and bullet points."""
    if not text:
        return text
    
    # Remove markdown headings (###, ##, #)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    
    # PRESERVE bold markers (**text**) for important keywords - keep them as is
    # Remove other markdown bold/italic markers (__text__, *text*, _text_)
    text = re.sub(r'__([^_]+)__', r'\1', text)  # Remove __bold__
    # Don't remove **bold** - preserve it for keywords
    # Remove italic markers that are not part of **bold**
    text = re.sub(r'(?<!\*)\*([^*]+?)(?!\*)\*', r'\1', text)  # Remove *italic* but not **bold**
    text = re.sub(r'(?<!_)_([^_]+?)(?!_)_', r'\1', text)  # Remove _italic_ but not __bold__
    
    # Convert bullet points from "- " to "• " (bullet character)
    text = re.sub(r'^(\s*)-\s+', r'\1• ', text, flags=re.MULTILINE)
    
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
4. FORMAT STRUCTURE - USE PLAIN TEXT WITH SELECTIVE FORMATTING:
   - Start with an introductory paragraph explaining the topic
   - Use numbered sections (1., 2., 3.) for main categories/topics - write them as plain text like "1. Topic Name:"
   - Under each numbered section, use bullet points with bullet character (•) for sub-items, NOT dash (-)
   - IMPORTANT: Use **keyword** format to make important keywords and terms bold (e.g., **GST**, **CGST**, **SGST**, **IGST**, **VAT**, **tax**, etc.)
   - Make section titles bold using **Title:** format (e.g., "**1. What is GST?**" or "**2. Types of GST:**")
   - DO NOT use other markdown formatting symbols like ###, ##, #, __, `, [], etc.
   - DO NOT use markdown headings (###, ##, #) - use plain numbered sections with bold titles instead
5. FORMATTING RULES:
   - Use bullet character (•) for bullet points, NOT dash (-)
   - Use numbered lists (1., 2., 3.) for main sections
   - Make section titles bold using **Title:** format (e.g., "**1. Types of GST:**")
   - Make important keywords and technical terms bold using **keyword** format throughout the answer
   - Do NOT use other markdown symbols (#, __, `, [], etc.) except ** for bold
6. SHOW CALCULATIONS: If discussing calculations or formulas, show the methodology step-by-step.
7. CRITICAL - ALWAYS RESPOND: You MUST always provide a response. Never say you cannot answer or that you don't have information.
8. CRITICAL - LANGUAGE: Respond COMPLETELY in English by default. If the user explicitly provided a different language (for example, 'tamil'), follow that preference and respond in that language.
9. CRITICAL - FORMATTING: Use **keyword** format ONLY for bold keywords and section titles. Use bullet character (•) for bullets. Do NOT use other markdown symbols (###, ##, #, __, `, [], etc.).
10. MINIMUM LENGTH: Your response must be at least 50 words and provide substantial, detailed information.

Now provide your detailed answer using bullet character (•) for bullets and **keyword** format for bold keywords and section titles, in the same language as the question:
"""
    return prompt


def highlight_answer_with_keywords(answer: str, important_words: Optional[List[str]] = None) -> str:
    """
    Highlight titles and important keywords in the answer.
    
    Args:
        answer: The answer text to format
        important_words: List of important words to highlight
    
    Returns:
        Formatted answer with highlighted titles and keywords
    """
    if not answer:
        return answer
    
    if not important_words:
        important_words = []
    
    # Convert important words to lowercase for case-insensitive matching
    important_words_lower = [word.lower() for word in important_words if word and len(word) > 2]
    
    if not important_words_lower:
        return answer
    
    # First, ensure titles are bold (lines starting with numbers like "1.", "2.", etc.)
    lines = answer.split('\n')
    processed_lines = []
    
    for line in lines:
        stripped = line.strip()
        # Check if line is a title (starts with number followed by text)
        if re.match(r'^\d+\.\s+.+', stripped):
            # Make sure title is bold
            if not stripped.startswith('**'):
                # Extract the number and title text
                match = re.match(r'^(\d+\.\s+)(.+)', stripped)
                if match:
                    processed_lines.append(f"**{match.group(1)}{match.group(2)}**")
                else:
                    processed_lines.append(f"**{stripped}**")
            else:
                processed_lines.append(line)
        else:
            processed_lines.append(line)
    
    answer = '\n'.join(processed_lines)
    
    # Highlight important keywords (case-insensitive, whole words only)
    # Sort by length (longest first) to avoid partial matches
    important_words_lower.sort(key=len, reverse=True)
    
    for imp_word in important_words_lower:
        if len(imp_word) > 2:
            # Escape special regex characters
            escaped_word = re.escape(imp_word)
            # Match whole word (case-insensitive), but not if already in ** markers
            pattern = r'(?<!\*)\b(' + escaped_word + r')\b(?!\*)'
            
            def replace_func(match):
                matched_text = match.group(1)
                # Check if already bold
                start_pos = match.start()
                if start_pos > 1 and answer[start_pos-2:start_pos+len(matched_text)+2].count('**') >= 2:
                    return matched_text
                return f"**{matched_text}**"
            
            answer = re.sub(pattern, replace_func, answer, flags=re.IGNORECASE)
    
    return answer

