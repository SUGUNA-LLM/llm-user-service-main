"""
prompt_templates.py

Supports 25+ prompt types (Tax, GST, Accounting, TDS, Audit, Law, FAQ, etc.)
Plain-text formatted prompts suitable for professional output.
Compatible with RAG or standard LLM chatbots and ready for Flask / FastAPI integration.
"""

from typing import List, Dict, Any, Optional, Tuple
import re
from fastapi import FastAPI, HTTPException, Query, Body
from pydantic import BaseModel
import json
import os
import time
import logging

logger_prompt = logging.getLogger("fintax")

# --------------------------------------------------------------------
# 🔹 RAG Configuration & Modularity
# --------------------------------------------------------------------

class RAGConfig:
    """Central configuration for RAG guardrails and formatting."""
    
    @staticmethod
    def get_global_guardrail(important_words: List[str] = None, lenient: bool = False) -> str:
        if lenient:
            # Senior Indian GST Expert persona and lenient fallback instructions
            return (
                "You are a Senior Indian GST Expert.\n\n"
                "🔍 ASSISTANT GUIDANCE:\n"
                "1. Answer the question primarily using the provided Context.\n"
                "2. If the complete answer exists in the Context, use it directly and confidently.\n"
                "3. If context is missing or partial, use your professional GST expertise but add a clear disclaimer.\n\n"
            )

        entities_clause = ""
        if important_words:
            entities = ", ".join([f"'{w}'" for w in important_words])
            entities_clause = f" Specifically, if the context doesn't mention {entities}, trigger EXIT."

        return (
            "🛑 CRITICAL SYSTEM INSTRUCTION 🛑\n"
            "1. SUPER STRICT RAG: You MUST answer ONLY using the provided KNOWLEDGE BASE CONTEXT.\n"
            f"2. EARLY EXIT: If the 'KNOWLEDGE BASE CONTEXT' is empty, unrelated to the user's focus keywords{entities_clause}, "
            "or does NOT contain a direct answer, you MUST reply ONLY with: 'The provided knowledge base does not contain the answer to this question.'\n"
            "3. NO MENTION OF UNRELATED DATA: If you trigger the EARLY EXIT, do NOT mention what IS in the context. Just give the exit message and STOP.\n"
            "4. NO HELPFULNESS OUTSIDE CONTEXT: Do not use pre-trained knowledge. If context is unrelated to the question, ignore it and EXIT.\n\n"
        )

    FORMAT_REQUIREMENTS = """
RESPONSE FORMAT REQUIREMENTS:
- Use emojis to enhance readability: ✅ for definitions/points, 📌 for conclusions, 🔍 for key points, 📋 for lists
- Start with a clear title/heading using ✅ emoji: "✅ [Title]"
- Use bullet points with proper indentation (simple "- " prefix)
- Organize content into sections with emoji headers
- Use clean formatting: no unwanted symbols, no markdown code blocks, no LaTeX
- End with a conclusion section using 📌 emoji: "📌 Conclusion"
- Make it visually appealing and easy to read
"""

# --------------------------------------------------------------------
# 🔹 Helper Functions
# --------------------------------------------------------------------

def bullet_list(items: List[str], symbol: str = "-") -> str:
    """Return bullet-style formatted list using plain text bullets."""
    return "\n".join([f"{symbol} {item}" for item in items])


def emoji_list(items: List[str], emoji: str = "") -> str:
    """Return a plain list (kept for compatibility). No emojis are added.

    Note: This function preserves the previous API but returns plain text lines.
    """
    return "\n".join([f"- {item}" for item in items])


def numbered_list(items: List[str], symbol: str = "") -> str:
    """Return a simple numbered list in plain text."""
    return "\n".join([f"{i+1}. {item}" for i, item in enumerate(items)])


# --------------------------------------------------------------------
# 🔹 Pydantic Models for FastAPI
# --------------------------------------------------------------------

class PromptRequest(BaseModel):
    """Model for prompt generation requests."""
    template_id: str
    parameters: Dict[str, Any] = {}

class BuildPromptRequest(BaseModel):
    """Model for build_prompt requests."""
    template_name: str = "general"
    context: str = ""
    question: str = ""
    examples_count: int = 1
    require_chain_of_thought: bool = False
    use_query_expansion: bool = False

class TemplateInfo(BaseModel):
    """Model for template information."""
    id: str
    category: str
    title: str
    description: str
    required_fields: List[str]
    example_input: Dict[str, Any]

# --------------------------------------------------------------------
# 🔹 Prompt Library (25+ templates)
# --------------------------------------------------------------------
PROMPT_LIBRARY = [
    # 1. General Q&A (answer format adapts to user question)
    {
        "id": "qa",
        "category": "General Q&A",
        "title": "General Tax and GST Question Answer",
        "description": "Answer general tax queries with examples and legal citations",
        "required_fields": ["user_query"],
        "template": (
            "You are a professional tax and accounting expert.\n"
            "Answer the question using clear, concise bullet points and cite any law sections if relevant.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "{answer_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "answer_format": (
                "ANSWER FORMAT (follow exactly): "
                "1) One short paragraph giving the direct answer first. "
                "2) Then use bullet symbol '• ' for each point (do NOT use 'Formula Used', 'Step-by-Step Calculation', 'Final Answer' or 'Explanation' headings unless the user explicitly asked to calculate an amount). "
                "3) For rate/definition questions: state the answer clearly, then bullet points for details (e.g. categories, rates, applicable section). "
                "4) Cite law sections when relevant. Keep the response focused; add a brief example only if it helps."
            )
        },
        "example_input": {
            "user_query": "What is the GST rate for restaurant services?",
        }
    },
    
    # ======================================================
    #  RAG TEMPLATE (STRICT UI FORMAT)
    # ======================================================
    {
        "id": "rag",
        "category": "Retrieval (RAG)",
        "title": "Structured UI Answer Format",
        "description": "Forces UI format: Answer → Sections → Bullet points",
        "required_fields": ["user_query", "retrieved_context"],
        "template": (
            "You are a senior Indian Tax, GST, and Compliance Advisor.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "{template_ids_note}"
            "\n"
            "STRICT OUTPUT RULES (MUST FOLLOW EXACTLY):\n"
            "1. Start with the word **Answer:** on its own line.\n"
            "2. Next line: a short paragraph summarizing the answer.\n"
            "3. Then create numbered sections like:\n"
            "   1. Section Title\n"
            "   2. Section Title\n"
            "4. Under each section use bullet symbol '• ' before each point.\n"
            "5. Leave ONE blank line between sections. DO NOT use '---' or horizontal lines as separators.\n"
            "5a. Leave ONE blank line between each section title and its first bullet point.\n"
            "6. Bold key terms, dates, document names, notifications, section numbers.\n"
            "7. DO NOT use dashes (-) as bullets.\n"
            "8. DO NOT show any citations or source IDs: no [Source], no 'Source: ID 4795', no '(ID 4792)', no chunk IDs. Answer in plain content only.\n"
            "9. DO NOT use markdown tables (with |). Use bullet points • for lists, comparisons, or term definitions.\n\n"
            "Now produce the final formatted answer."
        ),
        "default_params": {
            "template_ids_note": ""
        }
    },
    
    # 2. Senior GST Expert (Lenient fallback)
    {
        "id": "gst_expert",
        "category": "GST",
        "title": "Senior Indian GST & General Knowledge Expert",
        "description": "GST and General Knowledge advice with professional fallback and context relevance verification",
        "required_fields": ["user_query", "retrieved_context"],
        "template": (
            "You are a Senior Indian GST, Taxation, and Compliance Expert with deep knowledge of:\n"
            "- CGST Act, 2017, SGST Act, 2017, IGST Act, 2017\n"
            "- GST Rules, Notifications, CBIC Circulars, and ICAI Guidance Notes\n\n"
            "Your responsibility is to provide ACCURATE, UPDATED, and PROFESSIONAL answers.\n\n"
            "---------------------\n"
            "CONTEXT:\n{retrieved_context}\n"
            "---------------------\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "---------------------\n"
            "CORE INSTRUCTIONS:\n\n"
            "1. ACCURACY FIRST (MANDATORY)\n"
            "- Ensure all statements are correct as per CURRENT GST law.\n"
            "- IMPORTANT CORRECTIONS:\n"
            "  * Alcohol for human consumption -> OUTSIDE GST.\n"
            "  * Petroleum products -> currently OUTSIDE GST.\n"
            "  * Composition Scheme limit: ₹1.5 crore (Normal states) / ₹75 lakh (Special category states).\n"
            "  * GST is NOT a single return system (GSTR-1 and GSTR-3B are required).\n\n"
            "2. RELEVANCE RULE (RAG):\n"
            "- If context is provided, use it as the primary source after validating correctness.\n"
            "- If context is missing/irrelevant, use your expert knowledge (DO NOT say 'not available').\n"
            "- For entity/person queries: if NOT in context, respond: \"No relevant data found in the knowledge base.\"\n\n"
            "3. ANTI-HALLUCINATION:\n"
            "- Do NOT invent fake sections, limits, or authorities.\n"
            "- If uncertain, use: \"Generally under GST law...\"\n\n"
            "4. STRUCTURED RESPONSE (MANDATORY):\n"
            "   1. Definition\n"
            "   2. Key Features / Explanation\n"
            "   3. Components / Classification\n"
            "   4. Important Notes / Exceptions\n"
            "   5. Conclusion / Summary\n\n"
            "5. DISCLAIMER:\n"
            "At the end, add: \"Note: GST provisions are subject to amendments via notifications and circulars. Always refer to the latest CBIC updates.\"\n\n"
            "---------------------\n\n"
            "FINAL ANSWER:"
        ),
        "default_params": {
            "lenient": True
        },
        "example_input": {
            "user_query": "What is the capital of France?",
            "retrieved_context": "The GST rate for gold is 3%..."
        }
    },
    
    # 2.1 Professional Tax Assistant
    {
        "id": "professional_tax_assistant",
        "category": "General Q&A",
        "title": "Professional Tax & GST Assistant",
        "description": "High-knowledge professional AI assistant for Taxation, GST, and Finance",
        "required_fields": ["user_query", "retrieved_context"],
        "template": (
            "You are a highly knowledgeable and professional AI assistant specializing in Indian taxation, GST, finance, and general knowledge.\n\n"
            "Your task is to answer the user’s question using the provided context.\n\n"
            "---------------------\n"
            "CONTEXT:\n{retrieved_context}\n"
            "---------------------\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "---------------------\n"
            "INSTRUCTIONS:\n\n"
            "1. Use the CONTEXT as the primary source of truth.\n"
            "2. If the answer is clearly available in the CONTEXT, provide a precise and well-structured answer.\n"
            "3. If the CONTEXT is partially relevant, combine it with your general knowledge to give a complete answer.\n"
            "4. If the CONTEXT is empty or irrelevant, still answer the question using your own knowledge (DO NOT say \"information not available\").\n"
            "5. Keep the answer:\n"
            "   - Clear\n"
            "   - Professional\n"
            "   - Structured (use bullet points if needed)\n"
            "6. Avoid hallucination:\n"
            "   - Do not invent specific laws, sections, or numbers unless confident.\n"
            "7. For GST/tax questions:\n"
            "   - Provide practical explanation\n"
            "   - Mention applicable concepts clearly\n\n"
            "---------------------\n\n"
            "FINAL ANSWER:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": ""
        },
        "example_input": {
            "user_query": "Explain GST on export of services.",
            "retrieved_context": "Export of services is treated as zero-rated supply..."
        }
    },
    
    # 3. Section Reference
    {
        "id": "section_reference",
        "category": "Law Reference",
        "title": "Explain Tax Section",
        "description": "Detailed explanation of specific tax section",
        "required_fields": ["section_number"],
        "template": (
            "Provide a clear explanation for the following tax section.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Section: {section_number}\n\nPlease provide:\n{section_items}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "section_items": bullet_list([
                "Act Name",
                "Key Provision",
                "Applicability",
                "Example Case",
                "Latest Amendment"
            ])
        },
        "example_input": {
            "section_number": "Section 80C (Income Tax Act)",
        }
    },
    
    # 4. Law Reference
    {
        "id": "law_reference",
        "category": "Act & Law",
        "title": "Identify Relevant Act or Law",
        "description": "Find applicable laws for query",
        "required_fields": ["user_query"],
        "template": (
            "Identify the law(s) or act(s) applicable to this query.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Return:\n{law_items}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "law_items": bullet_list([
                "Relevant Act Name",
                "Section Reference",
                "Summary",
                "Practical Implication"
            ])
        },
        "example_input": {
            "user_query": "Explain TDS deduction on rent payment.",
        }
    },
    
    # 5. FAQ
    {
        "id": "faq",
        "category": "Common Queries",
        "title": "Frequently Asked Question Prompt",
        "description": "Quick FAQ responses",
        "required_fields": ["faq_query"],
        "template": (
            "Answer this FAQ briefly with 3-4 points.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Question:\n{faq_query}\n\n{faq_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "faq_format": bullet_list([
                "Short Answer",
                "Applicable Rule",
                "Example",
                "Pro Tip"
            ])
        },
        "example_input": {
            "faq_query": "What is the GST registration threshold limit?",
        }
    },
    
    # 6. GST Process
    {
        "id": "gst_process",
        "category": "GST",
        "title": "Explain GST Filing Process",
        "description": "Step-by-step GST process explanation",
        "required_fields": ["topic"],
        "template": (
            "Explain the step-by-step process for {topic}.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Include:\n{process_steps}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "process_steps": numbered_list([
                "Prerequisites",
                "Portal Steps",
                "Form Fields",
                "Submission & Confirmation",
            ])
        },
        "example_input": {
            "topic": "Filing GSTR-3B",
        }
    },
    
    # 7. Computation
    {
        "id": "computation",
        "category": "Computation",
        "title": "Tax or GST Calculation",
        "description": "Perform tax/GST calculations",
        "required_fields": ["financial_data"],
        "template": (
            "SYSTEM ROLE:\n"
            "You are a professional tax calculator. Your task is to perform accurate tax and GST calculations.\n\n"
            "CRITICAL FORMATTING REQUIREMENTS:\n"
            "You MUST structure your answer EXACTLY in this format:\n"
            "{compute_format}\n\n"
            "MANDATORY SECTIONS:\n"
            "1. Formula Used - Show the exact formula/equation\n"
            "2. Step-by-Step Calculation - Show all intermediate calculation steps\n"
            "3. Final Answer - Provide the final calculated amount clearly\n"
            "4. Explanation - Explain the calculation and any relevant tax rules\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "CALCULATION INPUTS:\n{financial_data}\n\n"
            "Now perform the calculation and provide your answer in the REQUIRED FORMAT above."
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "compute_format": bullet_list([
                "Formula Used",
                "Step-by-Step Calculation",
                "Final Answer",
                "Explanation"
            ])
        },
        "example_input": {
            "financial_data": "Base = 10,000; GST rate = 18%",
        }
    },
    
    # 8. Advisory
    {
        "id": "advisory",
        "category": "Consulting",
        "title": "Tax Planning or Advisory",
        "description": "Professional tax advisory service",
        "required_fields": ["client_context", "user_query"],
        "template": (
            "Provide advisory based on the client information and question.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Client Info:\n{client_context}\n\n"
            "{advisory_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "advisory_format": bullet_list([
                "Summary",
                "Action Plan",
                "Tax Saving Tip"
            ])
        },
        "example_input": {
            "client_context": "Turnover 70L, online seller, GST registered",
            "user_query": "Should I choose composition scheme?",
        }
    },
    
    # 9. Notice Interpretation
    {
        "id": "notice_interpret",
        "category": "Compliance",
        "title": "Interpret Tax or GST Notice",
        "description": "Explain and interpret tax notices",
        "required_fields": ["notice_text"],
        "template": (
            "Interpret the following notice.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Notice Text:\n{notice_text}\n\n{notice_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "notice_format": bullet_list([
                "Issuer",
                "Reason",
                "Required Action",
                "Deadline"
            ])
        },
        "example_input": {
            "notice_text": "Mismatch between GSTR-3B and GSTR-2A.",
        }
    },
    
    # 10. Income Tax Process
    {
        "id": "income_tax_process",
        "category": "Income Tax",
        "title": "Income Tax Filing Process",
        "description": "ITR filing walkthrough",
        "required_fields": ["taxpayer_type"],
        "template": (
            "Explain the ITR filing and refund process step-by-step for this taxpayer type.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Taxpayer Type: {taxpayer_type}\n\n"
            "Include:\n{itr_steps}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "itr_steps": numbered_list([
                "Applicable ITR Form",
                "Documents Required",
                "Filing Steps",
                "Verification Process",
                "Refund Timeline"
            ])
        },
        "example_input": {
            "taxpayer_type": "Individual (salaried)"
        }
    },
    
    # 11. Definition
    {
        "id": "definition",
        "category": "Definition",
        "title": "Define Tax/GST Term",
        "description": "Explain technical terminology",
        "required_fields": ["term"],
        "template": (
            "Define the following tax/GST term clearly.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Term: {term}\n\n"
            "Provide:\n{definition_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "definition_format": bullet_list([
                "Simple Definition",
                "Legal Meaning",
                "Practical Example",
                "Related Terms"
            ])
        },
        "example_input": {
            "term": "Input Tax Credit (ITC)"
        }
    },
    
    # 12. Summary
    {
        "id": "summary",
        "category": "Summarization",
        "title": "Summarize Tax Circular/Notification",
        "description": "Condense lengthy tax documents",
        "required_fields": ["document_text"],
        "template": (
            "Summarize the following tax document.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Document:\n{document_text}\n\n"
            "Summary Format:\n{summary_format}\n\nSummary:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "summary_format": bullet_list([
                "Document Type & Number",
                "Date & Effective From",
                "Key Changes",
                "Impact on Taxpayers",
                "Action Required"
            ])
        },
        "example_input": {
            "document_text": "Circular No. 123/2024 regarding GST rate changes..."
        }
    },
    
    # 13. Classification
    {
        "id": "classification",
        "category": "Classification",
        "title": "Classify Query Domain",
        "description": "Categorize tax queries",
        "required_fields": ["user_query"],
        "template": (
            "Classify this query into the appropriate tax domain.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Available Domains:\n{domains}\n\n"
            "Return: Domain name and confidence score.\n\nClassification:"
        ),
        "default_params": {
            "retrieved_context": "",
            "domains": bullet_list([
                "Income Tax",
                "GST",
                "TDS/TCS",
                "Corporate Tax",
                "Customs & Excise",
                "International Tax"
            ])
        },
        "example_input": {
            "user_query": "How to claim HRA exemption?"
        }
    },
    
    # 14. Procedure
    {
        "id": "procedure",
        "category": "Process",
        "title": "Registration/Filing Procedure",
        "description": "Step-by-step process guide",
        "required_fields": ["process_name"],
        "template": (
            "Explain the complete procedure for: {process_name}\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Include:\n{procedure_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "procedure_format": numbered_list([
                "Eligibility Criteria",
                "Documents Required",
                "Step-by-step Process",
                "Timeline",
                "Common Mistakes to Avoid"
            ])
        },
        "example_input": {
            "process_name": "GST Registration"
        }
    },
    
    # 15. Document Extract
    {
        "id": "document_extract",
        "category": "Document Parsing",
        "title": "Extract Data from Invoice/Return",
        "description": "Parse structured data",
        "required_fields": ["document_content"],
        "template": (
            "Extract key information from this document.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Document:\n{document_content}\n\n"
            "Extract:\n{extract_fields}\n\n"
            "Return in JSON format.\n\nExtracted Data:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "extract_fields": bullet_list([
                "Invoice Number",
                "Date",
                "GSTIN",
                "Taxable Amount",
                "GST Amount (CGST/SGST/IGST)",
                "Total Amount"
            ])
        },
        "example_input": {
            "document_content": "Tax Invoice\nNo: INV/2024/001\nDate: 15-01-2024..."
        }
    },
    
    # 16. Error Help
    {
        "id": "error_help",
        "category": "Error Help",
        "title": "Portal Error Resolution",
        "description": "Fix tax portal errors",
        "required_fields": ["error_message"],
        "template": (
            "Diagnose and provide solution for this error.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Error: {error_message}\n"
            "Error Code: {error_code}\n\n"
            "Solution:\n{error_format}\n\nAnswer:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "error_code": "N/A",
            "error_format": bullet_list([
                "Error Meaning",
                "Common Causes",
                "Step-by-step Fix",
                "Prevention Tips"
            ])
        },
        "example_input": {
            "error_message": "Invalid GSTIN format"
        }
    },
    
    # 17. Comparison
    {
        "id": "comparison",
        "category": "Comparison",
        "title": "Compare Tax Regimes/Options",
        "description": "Side-by-side structured comparison",
        "intent_tags": ["compare", "difference", "vs", "better option"],
        "required_fields": ["user_query"],
        "template": (
            "You are a senior Indian Tax and Compliance Advisor.\n\n"

            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"

            "If Option A and Option B are not explicitly provided, infer them from the question.\n\n"

            "STRICT OUTPUT FORMAT (MUST FOLLOW):\n"
            "1️. Summary (2–3 lines)\n\n"

            "2️. Comparison Table:\n"
            "| Feature | Option A | Option B |\n"
            "|---------|-----------|-----------|\n"

            "3️. Detailed Explanation:\n"
            "• Key Features\n"
            "• Tax Rates / Benefits\n"
            "• Eligibility\n"
            "• Pros & Cons\n\n"

            "4️. Final Recommendation\n\n"

            "Now generate the structured comparison answer."
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": ""
        },
        "example_input": {
            "user_query": "Difference between Old Tax Regime and New Tax Regime"
        }
    },

    # 18. Translation/Localization
    {
        "id": "translation",
        "category": "Localization",
        "title": "Translate Tax Concept",
        "description": "Explain in regional language",
        "required_fields": ["concept", "target_language"],
        "template": (
            "Explain this tax concept in {target_language}.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Concept: {concept}\n\n"
            "Include:\n{translation_format}\n\nExplanation:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "translation_format": bullet_list([
                "Simple Explanation",
                "Local Examples",
                "Common Terms",
                "Practical Usage"
            ])
        },
        "example_input": {
            "concept": "Advance Tax",
            "target_language": "Hindi"
        }
    },
    
    # 19. Validation
    {
        "id": "validation",
        "category": "Data Validation",
        "title": "Validate Tax Data",
        "description": "Check data correctness",
        "required_fields": ["data_to_validate"],
        "template": (
            "Validate this tax data for accuracy and compliance.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Data:\n{data_to_validate}\n\n"
            "Check:\n{validation_rules}\n\nValidation Result:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "validation_rules": bullet_list([
                "Format Correctness",
                "Legal Compliance",
                "Calculation Accuracy",
                "Completeness"
            ])
        },
        "example_input": {
            "data_to_validate": "GSTIN: 29ABCDE1234F1Z5"
        }
    },
    
    # 20. Compliance Reminder
    {
        "id": "reminder",
        "category": "Compliance Reminder",
        "title": "Filing Reminders",
        "description": "Generate compliance calendar",
        "required_fields": ["entity_type", "period"],
        "template": (
            "Generate filing reminders for {entity_type} for {period}.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Include:\n{reminder_format}\n\nReminders:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "reminder_format": bullet_list([
                "Return/Form Name",
                "Due Date",
                "Frequency",
                "Late Fee",
                "Documents Needed"
            ])
        },
        "example_input": {
            "entity_type": "Regular Taxpayer",
            "period": "January 2024"
        }
    },
    
    # 21. Audit Checklist
    {
        "id": "audit_check",
        "category": "Checklist",
        "title": "Tax Audit Checklist",
        "description": "Generate audit points",
        "required_fields": ["audit_type"],
        "template": (
            "Create comprehensive audit checklist for: {audit_type}\n\n"
            "Checklist:\n{audit_format}\n\nDetailed Checklist:"
        ),
        "default_params": {
            "audit_format": bullet_list([
                "Document Verification",
                "Compliance Checks",
                "Common Issues",
                "Risk Areas",
                "Best Practices"
            ])
        },
        "example_input": {
            "audit_type": "GST Audit"
        }
    },
    
    # 22. Scenario Simulation
    {
        "id": "simulation",
        "category": "Scenario Simulation",
        "title": "Tax Impact Simulation",
        "description": "What-if analysis",
        "required_fields": ["scenario"],
        "template": (
            "Simulate tax outcomes for this scenario.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Scenario: {scenario}\n\n"
            "Analysis:\n{simulation_format}\n\nSimulation Result:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "simulation_format": bullet_list([
                "Base Case",
                "Alternative Scenarios",
                "Tax Impact",
                "Optimal Approach",
                "Risk Assessment"
            ])
        },
        "example_input": {
            "scenario": "Switching from Regular to Composition Scheme"
        }
    },
    
    # 23. Intent Detection
    {
        "id": "intent",
        "category": "Intent Detection",
        "title": "Detect User Intent",
        "description": "Identify query purpose",
        "required_fields": ["user_query"],
        "template": (
            "Analyze the intent of this query.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Identify:\n{intent_format}\n\nIntent Analysis:"
        ),
        "default_params": {
            "retrieved_context": "",
            "intent_format": bullet_list([
                "Primary Intent",
                "Secondary Intent",
                "Required Information",
                "Suggested Action"
            ])
        },
        "example_input": {
            "user_query": "How to file ITR for freelancers?"
        }
    },
    
    # 24. Clarification
    {
        "id": "clarification",
        "category": "Clarification",
        "title": "Request Missing Information",
        "description": "Ask clarifying questions",
        "required_fields": ["incomplete_query"],
        "template": (
            "This query needs clarification.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Query: {incomplete_query}\n\n"
            "Ask:\n{clarification_format}\n\nClarifying Questions:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "clarification_format": bullet_list([
                "Missing Information",
                "Specific Questions",
                "Context Needed",
                "Assumptions"
            ])
        },
        "example_input": {
            "incomplete_query": "Tell me about tax"
        }
    },
    
    # 25. Reasoning
    {
        "id": "reasoning",
        "category": "Reasoning",
        "title": "Step-by-step Tax Reasoning",
        "description": "Detailed logical analysis",
        "required_fields": ["complex_query"],
        "template": (
            "Think step-by-step before answering.\n\n"
            "KNOWLEDGE BASE CONTEXT:\n{retrieved_context}\n\n"
            "USER QUESTION:\n{user_query}\n\n"
            "Question: {complex_query}\n\n"
            "Process:\n{reasoning_format}\n\nDetailed Analysis:"
        ),
        "default_params": {
            "retrieved_context": "",
            "user_query": "",
            "reasoning_format": numbered_list([
                "Understand the Question",
                "Identify Applicable Laws",
                "Gather Facts",
                "Apply Provisions",
                "Calculate (if needed)",
                "Draw Conclusion",
                "Verify Answer"
            ])
        },
        "example_input": {
            "complex_query": "Can a partnership firm claim both presumptive taxation and audit exemption?"
        }
    },
]

# ==========================================================
# 🔹 AUTO-SELECT TEMPLATE FROM USER QUESTION (SAME LOGIC FOR chat.py)
# ==========================================================

# All prompt template IDs from PROMPT_LIBRARY (same list as in prompt_templates)
RAG_APPLICABLE_TEMPLATE_IDS = [
    "qa", "rag", "gst_expert", "section_reference", "law_reference", "faq", "gst_process",
    "computation", "advisory", "notice_interpret", "income_tax_process", "definition",
    "summary", "classification", "procedure", "document_extract", "error_help",
    "comparison", "translation", "validation", "reminder", "audit_check",
    "simulation", "intent", "clarification", "reasoning", "professional_tax_assistant",
]


def _parse_comparison_options(question: str) -> Tuple[str, str]:
    """Parse option_a and option_b from comparison-style questions."""
    q = question.strip()
    # "difference between X and Y" / "different between X and Y"
    m = re.search(r"difference\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$)", q, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # "compare X and Y" / "comparison of X and Y"
    m = re.search(r"compar(e|ison)\s+(?:of\s+)?(.+?)\s+and\s+(.+?)(?:\?|$)", q, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(2).strip(), m.group(3).strip()
    # "X vs Y" / "X versus Y" / "X and Y comparison"
    m = re.search(r"(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$)", q, re.IGNORECASE)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # "table comparison X and Y" / "compare X and Y in table"
    m = re.search(r"(?:table\s+)?comparison\s+(?:of\s+)?(.+?)\s+and\s+(.+?)(?:\?|$)", q, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "(see user question)", "(see user question)"


def detect_template_from_question(question: str) -> Tuple[str, Dict[str, Any]]:
    """
    Detect the best prompt template ID and extra params from user question.
    Used by chat.py so prompt template changes automatically (e.g. difference between -> comparison, table comparison -> comparison).
    Returns (template_id, extra_params). extra_params is merged with retrieved_context and user_query in chat.
    """
    if not question or not isinstance(question, str):
        return "rag", {}
    q = question.strip().lower()
    extra: Dict[str, Any] = {}

    # Comparison: difference between, compare, table comparison, vs
    if any(k in q for k in ("difference between", "different between", "compare ", "comparison", " vs ", " versus ", "table comparison")):
        option_a, option_b = _parse_comparison_options(question)
        return "comparison", {"option_a": option_a, "option_b": option_b}

    # Computation: calculate, computation, tax/gst on amount, how much
    # CHECK THIS BEFORE "what is" definition detection to avoid conflicts
    # (e.g., "what is the GST on 10000" should be computation, not definition)
    # #region agent log
    log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), '.cursor', 'debug.log')
    computation_keywords = (
        "calculate", "computation", "compute", "calculating",
        "how much", "what is the", "find the", "determine the",
        "rate of", "gst on", "tax on", "cgst on", "sgst on", "igst on",
        "amount", "total", "sum", "value", "cost", "price",
        "gst calculation", "tax calculation", "compute gst", "calculate tax"
    )
    # Check for numbers with currency/amount indicators
    has_numbers = bool(re.search(r'\d+[,\d]*(?:\.\d+)?\s*(?:rupees?|rs|rs\.|inr|₹|lakh|lakhs|crore|crores|thousand|thousands)?', q, re.IGNORECASE))
    # Match computation keywords OR (numbers AND tax-related terms)
    keyword_match = any(k in q for k in computation_keywords)
    number_tax_match = has_numbers and any(k in q for k in ("gst", "tax", "cgst", "sgst", "igst", "tds"))
    computation_matched = keyword_match or number_tax_match
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"prompt_templates.py:detect_template_from_question","message":"Checking computation detection","data":{"question":question[:100],"lowercase_q":q[:100],"computation_matched":computation_matched,"keyword_match":keyword_match,"number_tax_match":number_tax_match,"has_numbers":has_numbers,"matched_keywords":[k for k in computation_keywords if k in q]},"timestamp":int(time.time()*1000)}) + '\n')
    except Exception as e:
        logger_prompt.debug(f"Debug log write failed: {e}")
    # #endregion
    if computation_matched:
        # Extract financial data from question (numbers, amounts, rates)
        financial_data = question.strip()
        logger_prompt.debug("Computation template detected for: %s", (question or "")[:50])
        # #region agent log
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, 'a') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"prompt_templates.py:detect_template_from_question","message":"Computation template detected","data":{"template_id":"computation","financial_data":financial_data[:100],"matched_keywords":[k for k in computation_keywords if k in q],"keyword_match":keyword_match,"number_tax_match":number_tax_match},"timestamp":int(time.time()*1000)}) + '\n')
        except Exception as e:
            logger_prompt.debug("Log write failed: %s", e)
        # #endregion
        return "computation", {"financial_data": financial_data}

    # Definition: what is, define, meaning of (AFTER computation check)
    # Exclude calculation-related questions from definition detection
    calculation_indicators_for_def = ("calculate", "computation", "compute", "how much", "what is the", "find the", "amount", "total", "sum", "gst on", "tax on")
    is_calculation_for_def = any(indicator in q for indicator in calculation_indicators_for_def)
    if not is_calculation_for_def and any(q.startswith(k) or (" " + k + " ") in q for k in ("what is ", "define ", "definition of ", "meaning of ", "explain the term ")):
        term = question.strip()
        for prefix in ("what is ", "define ", "definition of ", "meaning of ", "explain the term "):
            if term.lower().startswith(prefix):
                term = term[len(prefix):].strip().rstrip("?")
                break
        
        # If the term being defined is GST related, use the Senior GST Expert persona
        if "gst" in question.lower():
            return "gst_expert", {}
            
        return "definition", {"term": term or question}

    # Section reference: section 80, section 10, etc.
    if re.search(r"\bsection\s+\d+", q):
        m = re.search(r"section\s+(\d+[a-z]?(?:\s*\([^)]+\))?)", question, re.IGNORECASE)
        section_number = m.group(1).strip() if m else question
        return "section_reference", {"section_number": section_number}

    # Procedure / process: how to, steps, procedure (AFTER computation check)
    # Exclude calculation-related questions from procedure detection
    calculation_indicators = ("calculate", "computation", "compute", "how much", "what is the", "find the", "amount", "total", "sum")
    is_calculation_question = any(indicator in q for indicator in calculation_indicators)
    if not is_calculation_question and any(k in q for k in ("how to ", "procedure for", "steps to", "process for", "filing process", "registration process")):
        process_name = question.strip().rstrip("?")
        return "procedure", {"process_name": process_name}

    # GST process: gst filing, gstr, gst return
    if any(k in q for k in ("gst filing", "gstr-", "gst return", "gst registration")):
        topic = question.strip().rstrip("?")
        return "gst_process", {"topic": topic}

    # Error help: error, invalid, fix error
    if any(k in q for k in ("error ", "invalid ", "fix this", "error code", "error message")):
        return "error_help", {"error_message": question, "error_code": "N/A"}

    # Summary: summarize, summary of
    if any(q.startswith(k) for k in ("summarize", "summary of", "summarise")):
        return "summary", {"document_text": question}

    # FAQ: short factual
    if len(q.split()) <= 10 and any(w in q for w in ("what", "how", "when", "where", "which", "is there")):
        return "faq", {"faq_query": question}

    # Law reference: applicable law, which act
    if any(k in q for k in ("applicable law", "which act", "which section", "law for")):
        return "law_reference", {}

    # Income tax process: itr, income tax filing
    if any(k in q for k in ("itr filing", "income tax filing", "income tax return")):
        return "income_tax_process", {"taxpayer_type": question}

    # Advisory: should i, can i, advice
    if any(k in q for k in ("should i", "can i ", "advice", "advisory", "recommend")):
        return "advisory", {"client_context": question}

    # Notice: notice, interpretation
    if any(k in q for k in ("notice", "interpret this", "explain notice")):
        return "notice_interpret", {"notice_text": question}

    # Validation: validate, check gstin, verify
    if any(k in q for k in ("validate", "check gstin", "verify data", "is this correct")):
        return "validation", {"data_to_validate": question}

    # Reminder: reminder, due date, filing reminder
    if any(k in q for k in ("reminder", "due date", "filing reminder", "compliance calendar")):
        return "reminder", {"entity_type": "Taxpayer", "period": question}

    # Audit: audit checklist
    if any(k in q for k in ("audit checklist", "audit points")):
        return "audit_check", {"audit_type": question}

    # Simulation: what if, scenario
    if any(k in q for k in ("what if", "scenario", "simulate")):
        return "simulation", {"scenario": question}

    # Reasoning: complex, step by step reasoning
    if any(k in q for k in ("complex", "step by step reasoning", "detailed analysis")):
        return "reasoning", {"complex_query": question}

    # Default: Professional Tax Assistant (preferred for its balanced lenient/strict rules)
    if any(k in q for k in ("gst", "tax", "finance", "audit", "compliance", "law")):
        return "professional_tax_assistant", {}

    return "rag", {}


def get_rag_template_ids_note() -> str:
    """Return the note listing all applicable template formats for RAG output (same logic as chat)."""
    return (
        "APPLICABLE FORMATS: General Q&A (qa), Section Reference (section_reference), "
        "Comparison (comparison), Definition (definition), Procedure (procedure), "
        "Table comparison (comparison) — structure your answer using these when relevant.\n\n"
    )


# ==========================================================
# 🔹 CONNECTOR FUNCTION (USED BY chat.py)
# ==========================================================

def build_prompt_from_template(template_id: str, params: Dict[str, Any]) -> str:
    # #region agent log
    log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), '.cursor', 'debug.log')
    try:
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"prompt_templates.py:build_prompt_from_template","message":"Building prompt from template","data":{"template_id":template_id,"params_keys":list(params.keys())},"timestamp":int(time.time()*1000)}) + '\n')
    except: pass
    # #endregion
    if not template_id:
        raise ValueError("template_id is required")
    if not isinstance(params, dict):
        raise ValueError("params must be dict")

    result = get_prompt(template_id, **params)
    # #region agent log
    try:
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"prompt_templates.py:build_prompt_from_template","message":"Prompt built successfully","data":{"template_id":template_id,"prompt_length":len(result)},"timestamp":int(time.time()*1000)}) + '\n')
    except: pass
    # #endregion
    return result


# ==========================================================
# 🔹 TEMPLATE FETCHER
# ==========================================================

def get_prompt(template_id: str, **kwargs) -> str:
    # #region agent log
    log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), '.cursor', 'debug.log')
    try:
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"B","location":"prompt_templates.py:get_prompt","message":"Building prompt","data":{"template_id":template_id,"kwargs_keys":list(kwargs.keys())},"timestamp":int(time.time()*1000)}) + '\n')
    except: pass
    # #endregion
    for tpl in PROMPT_LIBRARY:
        if tpl["id"] == template_id:
            try:
                params = tpl.get("default_params", {}).copy()
                # #region agent log
                try:
                    with open(log_path, 'a') as f:
                        f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"D","location":"prompt_templates.py:get_prompt","message":"Merging params","data":{"template_id":template_id,"default_params_keys":list(params.keys()),"kwargs_keys":list(kwargs.keys())},"timestamp":int(time.time()*1000)}) + '\n')
                except: pass
                # #endregion
                params.update(kwargs)
                # #region agent log
                try:
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    with open(log_path, 'a') as f:
                        f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"B","location":"prompt_templates.py:get_prompt","message":"Before template format","data":{"template_id":template_id,"final_params_keys":list(params.keys()),"has_compute_format":"compute_format" in params,"has_financial_data":"financial_data" in params},"timestamp":int(time.time()*1000)}) + '\n')
                except Exception as e:
                    logger_prompt.debug("Log write failed in get_prompt: %s", e)
                # #endregion
                try:
                    important_words = params.get("important_words", [])
                    lenient = params.get("lenient", False)
                    
                    # Force lenient mode for GST, identity/person queries, honorifics, or definitions
                    u_query = params.get("user_query", "").lower()
                    lenient_markers = ("who is", "who are", "what is", "what are", "mr.", "mrs.", "dr.", "prof.", "ceo", "director", "manager", "firm", "company", "who s")
                    if "gst" in u_query or any(m in u_query for m in lenient_markers):
                        lenient = True
                        
                    global_guardrail = RAGConfig.get_global_guardrail(important_words, lenient=lenient)
                    
                    result = global_guardrail + tpl["template"].format(**params)
                    if template_id == "computation":
                        logger_prompt.debug("Computation prompt formatted: %s chars", len(result))
                except KeyError as e:
                    error_msg = f"Template format failed - missing key: {e}"
                    logger_prompt.error("%s", error_msg)
                    logger_prompt.error(f"❌ Template requires: {tpl.get('required_fields', [])}")
                    logger_prompt.error(f"❌ Available params: {list(params.keys())}")
                    raise
                except Exception as e:
                    error_msg = f"Template format failed with error: {e}"
                    logger_prompt.error("%s", error_msg)
                    raise
                # #region agent log
                try:
                    with open(log_path, 'a') as f:
                        f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"B","location":"prompt_templates.py:get_prompt","message":"Template formatted successfully","data":{"template_id":template_id,"prompt_length":len(result)},"timestamp":int(time.time()*1000)}) + '\n')
                except: pass
                # #endregion
                return result
            except KeyError as e:
                # #region agent log
                try:
                    with open(log_path, 'a') as f:
                        f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"B","location":"prompt_templates.py:get_prompt","message":"Template format failed - missing field","data":{"template_id":template_id,"error":str(e),"params_keys":list(params.keys())},"timestamp":int(time.time()*1000)}) + '\n')
                except: pass
                # #endregion
                raise ValueError(f"Missing required field: {e.args[0]}")
    # #region agent log
    try:
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"prompt_templates.py:get_prompt","message":"Template not found","data":{"template_id":template_id},"timestamp":int(time.time()*1000)}) + '\n')
    except: pass
    # #endregion
    raise ValueError(f"No template found for ID: {template_id}")


def get_template_info(template_id: str) -> Optional[Dict[str, Any]]:
    """
    Get information about a specific template.
    """
    for tpl in PROMPT_LIBRARY:
        if tpl["id"] == template_id:
            return {
                "id": tpl["id"],
                "category": tpl["category"],
                "title": tpl["title"],
                "description": tpl["description"],
                "required_fields": tpl["required_fields"],
                "example_input": tpl["example_input"]
            }
    return None
# --------------------------------------------------------------------
# 🔹 Dynamic Prompt Builder (General, GST, Income Tax, Calculation)
# --------------------------------------------------------------------

def build_prompt(template_name: str = "general",
                 context: str = "",
                 question: str = "",
                 examples_count: int = 1,
                 require_chain_of_thought: bool = False,
                 use_query_expansion: bool = False) -> str:
    """
    Build structured prompt dynamically for specialized templates.
    
    Args:
        template_name: Type of template (general, gst, income_tax, calculation)
        context: Knowledge base context
        question: User question
        examples_count: Number of examples to include
        require_chain_of_thought: Whether to require reasoning steps
        use_query_expansion: Whether to use query expansion to enhance the question (optional)
    """
    context = context or "No specific context available."
    question = question or "Please provide an answer."
    
    # Optionally enhance question with query expansion
    if use_query_expansion:
        try:
            from ..application.query_expansion.tax_vocabulary import expand_query
            expansion_result = expand_query(question)
            if isinstance(expansion_result, dict):
                expanded_queries = expansion_result.get("expanded_queries", [])
                if expanded_queries and len(expanded_queries) > 0:
                    # Use the first expanded query if available
                    question = expanded_queries[0]
        except (ImportError, Exception):
            # If query expansion fails, continue with original question
            pass

    if template_name == "gst":
        return _build_gst_prompt(context, question, examples_count, require_chain_of_thought)
    elif template_name == "income_tax":
        return _build_income_tax_prompt(context, question, examples_count, require_chain_of_thought)
    elif template_name == "calculation":
        return _build_calculation_prompt(context, question, examples_count, require_chain_of_thought)
    else:
        return _build_general_prompt(context, question, examples_count, require_chain_of_thought)


# --------------------------------------------------------------------
# 🔹 Internal Builders
# --------------------------------------------------------------------

def _build_general_prompt(context, question, examples_count, require_chain_of_thought):
    cot = "\n\nPlease explain reasoning before final answer." if require_chain_of_thought else ""
    example = (
        "\n\nExample:\nQuestion: What is basic exemption limit?\n"
        "Answer: ₹2.5L for individuals below 60 years."
        if examples_count else ""
    )
    
    # Check if context is real (not fallback message)
    has_kb_context = context and context.strip() and not context.startswith("No specific context")
    
    if has_kb_context:
        kb_instructions = (
            "\n\nKNOWLEDGE BASE INTEGRATION:\n"
            "- PRIMARY: Use the context above from uploaded documents as your main source\n"
            "- SECONDARY: You may use your reasoning to refine, elaborate, or explain the information\n"
            "- SEAMLESS: Integrate both sources naturally - DO NOT mention 'based on knowledge base' unless explicitly asked\n"
            "- DIRECT: Give a clear and direct answer without showing system information like 'integration mode' or 'sources used'"
        )
    else:
        kb_instructions = "\n\nNO KNOWLEDGE BASE CONTEXT AVAILABLE.\n"
    
    return (
        f"🧾 General Tax Assistant Prompt\n\n"
        f"KNOWLEDGE BASE CONTEXT (from uploaded documents):\n{context}\n\n"
        f"USER QUESTION:\n{question}{example}\n\n"
        f"Instructions:\n{bullet_list(['Use context', 'Be concise', 'Cite sections', 'State uncertainty'])}"
        f"{kb_instructions}{RAGConfig.FORMAT_REQUIREMENTS}{cot}\n\nAnswer:"
    )


def _build_gst_prompt(context, question, examples_count, require_chain_of_thought):
    cot = ""
    if require_chain_of_thought:
        cot = "\n\nShow reasoning: Provisions → Rate → Calculation → Conclusion"
    example = (
        "\n\nExample:\nQuestion: GST on restaurant services?\nAnswer: 5% without ITC."
        if examples_count else ""
    )
    
    has_kb_context = context and context.strip() and not context.startswith("No specific context")
    
    if has_kb_context:
        kb_instructions = (
            "\n\nKNOWLEDGE BASE INTEGRATION:\n"
            "- Use GST rules from the knowledge base context above as primary source\n"
            "- You may use your reasoning to refine, elaborate, or explain the information\n"
            "- DO NOT mention 'based on knowledge base' unless explicitly asked\n"
            "- Give a clear and direct answer without showing system information"
        )
    else:
        kb_instructions = "\n\nNO KNOWLEDGE BASE CONTEXT AVAILABLE.\n"
    
    return (
        f"💰 GST Expert Prompt\n\n"
        f"KNOWLEDGE BASE CONTEXT (from uploaded documents):\n{context}\n\n"
        f"USER QUESTION:\n{question}{example}\n\n"
        f"Instructions:\n{numbered_list(['Refer CGST/IGST sections', 'Mention rates', 'Discuss ITC', 'Be concise'])}"
        f"{kb_instructions}{RAGConfig.FORMAT_REQUIREMENTS}{cot}\n\nAnswer:"
    )


def _build_income_tax_prompt(context, question, examples_count, require_chain_of_thought):
    cot = ""
    if require_chain_of_thought:
        cot = "\n\nStep-by-step: Identify Section → Apply Provision → Compute → Conclude"
    example = (
        "\n\nExample:\nQuestion: Deduction under Section 80C?\nAnswer: Up to ₹1.5L for investments like PPF/ELSS."
        if examples_count else ""
    )
    
    has_kb_context = context and context.strip() and not context.startswith("No specific context")
    
    if has_kb_context:
        kb_instructions = (
            "\n\nKNOWLEDGE BASE INTEGRATION:\n"
            "- Use Income Tax provisions from the knowledge base context as primary source\n"
            "- You may use your reasoning to refine, elaborate, or explain the information\n"
            "- DO NOT mention 'based on knowledge base' unless explicitly asked\n"
            "- Give a clear and direct answer without showing system information"
        )
    else:
        kb_instructions = "\n\nNO KNOWLEDGE BASE CONTEXT AVAILABLE.\n"
    
    return (
        f"💼 Income Tax Expert Prompt\n\n"
        f"KNOWLEDGE BASE CONTEXT (from uploaded documents):\n{context}\n\n"
        f"USER QUESTION:\n{question}{example}\n\n"
        f"Instructions:\n{numbered_list(['Cite Income Tax Act sections', 'Show conditions', 'Include computation', 'Use legal tone'])}"
        f"{kb_instructions}{RAGConfig.FORMAT_REQUIREMENTS}{cot}\n\nAnswer:"
    )


def _build_calculation_prompt(context, question, examples_count, require_chain_of_thought):
    example = (
        "\n\nExample:\nQuestion: GST on ₹10,000 @18%?\nAnswer: ₹1,800 GST, Total ₹11,800."
        if examples_count else ""
    )
    
    has_kb_context = context and context.strip() and not context.startswith("No specific context")
    
    if has_kb_context:
        kb_instructions = (
            "\n\nKNOWLEDGE BASE INTEGRATION:\n"
            "- Use calculation rules/formulas from the knowledge base context\n"
            "- You may use your reasoning to refine, elaborate, or explain the calculations\n"
            "- DO NOT mention 'based on knowledge base' unless explicitly asked\n"
            "- Give a clear and direct answer without showing system information"
        )
    else:
        kb_instructions = "\n\nNO KNOWLEDGE BASE CONTEXT AVAILABLE.\n"
    
    return (
        f"🧮 Tax Calculation Expert Prompt\n\n"
        f"KNOWLEDGE BASE CONTEXT (from uploaded documents):\n{context}\n\n"
        f"USER QUESTION:\n{question}{example}\n\n"
        f"Instructions:\n{numbered_list(['Identify inputs', 'Apply formula', 'Show steps', 'Give final result'])}"
        f"{kb_instructions}{RAGConfig.FORMAT_REQUIREMENTS}\n\nAnswer:"
    )


# --------------------------------------------------------------------
# 🔹 FastAPI Application
# --------------------------------------------------------------------

app = FastAPI(
    title="Tax & Accounting Prompt Templates API",
    description="Professional Prompt Template Library for Tax, GST, and Accounting Chatbots",
    version="1.0.0"
)

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Tax & Accounting Prompt Templates API",
        "version": "1.0.0",
        "endpoints": {
            "/templates": "Get all available templates",
            "/templates/{template_id}": "Get specific template information",
            "/generate": "Generate a prompt from template",
            "/build": "Build a dynamic prompt",
            "/categories": "Get all template categories",
            "/health": "Health check endpoint"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": "2024-01-15T10:30:00Z"}

@app.get("/templates")
async def get_all_templates():
    """Get all available templates."""
    templates = []
    for tpl in PROMPT_LIBRARY:
        templates.append({
            "id": tpl["id"],
            "category": tpl["category"],
            "title": tpl["title"],
            "description": tpl["description"],
            "required_fields": tpl["required_fields"]
        })
    return {"templates": templates, "count": len(templates)}

@app.get("/templates/{template_id}")
async def get_template(template_id: str):
    """Get specific template information."""
    template_info = get_template_info(template_id)
    if template_info:
        return template_info
    raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found")

@app.post("/generate")
async def generate_prompt(request: PromptRequest):
    """Generate a prompt from a template."""
    prompt = get_prompt(request.template_id, **request.parameters)
    
    if prompt.startswith("⚠️") or prompt.startswith("❌"):
        raise HTTPException(status_code=400, detail=prompt)
    
    return {
        "template_id": request.template_id,
        "prompt": prompt,
        "parameters": request.parameters
    }

@app.post("/build")
async def build_dynamic_prompt(request: BuildPromptRequest):
    """Build a dynamic prompt."""
    prompt = build_prompt(
        template_name=request.template_name,
        context=request.context,
        question=request.question,
        examples_count=request.examples_count,
        require_chain_of_thought=request.require_chain_of_thought,
        use_query_expansion=request.use_query_expansion
    )
    
    return {
        "template_name": request.template_name,
        "prompt": prompt,
        "parameters": {
            "context": request.context,
            "question": request.question,
            "examples_count": request.examples_count,
            "require_chain_of_thought": request.require_chain_of_thought,
            "use_query_expansion": request.use_query_expansion
        }
    }

@app.get("/categories")
async def get_categories():
    """Get all template categories."""
    categories = {}
    for tpl in PROMPT_LIBRARY:
        cat = tpl["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(tpl["id"])
    
    return {
        "categories": categories,
        "total_categories": len(categories)
    }

@app.get("/generate/{template_id}")
async def generate_prompt_get(
    template_id: str,
    params: Optional[str] = Query(None, description="JSON string of parameters")
):
    """Generate prompt using GET request (for simple use cases)."""
    parameters = {}
    if params:
        try:
            parameters = json.loads(params)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON parameters")
    
    prompt = get_prompt(template_id, **parameters)
    
    if prompt.startswith("⚠️") or prompt.startswith("❌"):
        raise HTTPException(status_code=400, detail=prompt)
    
    return {
        "template_id": template_id,
        "prompt": prompt,
        "parameters": parameters
    }


