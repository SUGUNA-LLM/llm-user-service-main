"""
OpenRouter API service for LLM calls.
"""
import logging
import time
import requests
from typing import Dict, Any
from fastapi import HTTPException

from .llm_service import detect_language

logger = logging.getLogger("fintax")

# Retry configuration
MAX_RETRIES = 5  # Increased from 3 to handle persistent 503 errors
INITIAL_RETRY_DELAY = 2  # seconds - increased initial delay
MAX_RETRY_DELAY = 15  # seconds - increased max delay
RETRYABLE_STATUS_CODES = [429, 500, 502, 503, 504]  # Rate limit, server errors, gateway errors

# Dynamic max token control (enterprise: fit response within model context, reduce truncation)
MAX_MODEL_TOKENS = 8000
SAFETY_BUFFER = 800  # Production-safe: leaves room for full completion (was 1200)


def call_openrouter_chat(prompt_text: str, api_key: str, model: str, timeout: int = 30) -> Dict[str, Any]:
    """Call OpenRouter API with the given prompt."""
    if not api_key:
        error_msg = "Missing OPENROUTER_API_KEY in .env file. Please set OPENROUTER_API_KEY environment variable."
        logger.error(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)
    
    if not api_key.strip():
        error_msg = "OPENROUTER_API_KEY is empty. Please set a valid API key in .env file."
        logger.error(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)

    headers = {
        "Authorization": "Bearer {}".format(api_key),
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8001",
        "X-Title": "LLM User Service"
    }

    # Detect language from prompt to add system message if needed
    question_lang = detect_language(prompt_text)
    
    # Parse prompt to extract system role and user content for better chat model integration
    messages = []
    system_content = None
    user_content = prompt_text
    
    # Check if prompt contains SYSTEM ROLE section (from enterprise prompt template)
    if "SYSTEM ROLE:" in prompt_text:
        # Extract system role and rules
        system_start = prompt_text.find("SYSTEM ROLE:")
        # Find CONTEXT section (support multiple header variants for "Our Data's" / KB context)
        context_start = prompt_text.find("CONTEXT (INTERNAL")
        if context_start == -1:
            context_start = prompt_text.find("CONTEXT (INTERNAL —")
        if context_start == -1:
            context_start = prompt_text.find("CONTEXT (INTERNAL -")
        if context_start == -1:
            context_start = prompt_text.find("CONTEXT:")
        user_question_start = prompt_text.find("USER QUESTION:")
        final_answer_start = prompt_text.find("FINAL ANSWER:")
        
        if system_start != -1 and user_question_start != -1:
            # Extract system content (from SYSTEM ROLE to CONTEXT, or to USER QUESTION if no CONTEXT)
            # System should only contain rules, NOT the KB context
            if context_start != -1 and context_start > system_start:
                # Extract system content up to CONTEXT section (rules only)
                system_section = prompt_text[system_start:context_start].replace("SYSTEM ROLE:", "").strip()
            else:
                # No CONTEXT section, extract up to USER QUESTION
                system_section = prompt_text[system_start:user_question_start].replace("SYSTEM ROLE:", "").strip()
            
            # Extract CONTEXT section (KB data / "Our Data's") - MUST be in user message so LLM uses it
            context_section = ""
            if context_start != -1 and context_start < user_question_start:
                # Find where CONTEXT section ends (before USER QUESTION)
                context_end = prompt_text.find("\n\nUSER QUESTION:", context_start)
                if context_end == -1:
                    context_end = prompt_text.find("\nUSER QUESTION:", context_start)
                if context_end == -1:
                    context_end = user_question_start
                # Raw slice: CONTEXT header + body
                context_text = prompt_text[context_start:context_end]
                # Remove CONTEXT header line (handle all variants)
                context_section = context_text.replace("CONTEXT (INTERNAL — DO NOT MENTION):", "").strip()
                context_section = context_section.replace("CONTEXT (INTERNAL - DO NOT MENTION):", "").strip()
                context_section = context_section.replace("CONTEXT (INTERNAL):", "").strip()
                context_section = context_section.replace("CONTEXT:", "").strip()
                # If stripping left empty but we have content (e.g. encoding), use content after first line (header)
                if not context_section.strip() and context_text.strip():
                    lines = context_text.split("\n", 1)
                    context_section = (lines[1].strip() if len(lines) > 1 else context_text).strip()
            
            # Extract user question
            if final_answer_start != -1:
                user_question_section = prompt_text[user_question_start:final_answer_start].replace("USER QUESTION:", "").strip()
            else:
                user_question_section = prompt_text[user_question_start:].replace("USER QUESTION:", "").strip()
            
            # Always combine CONTEXT + USER QUESTION for user message (Our Data's must be in user message)
            if context_section and context_section.strip():
                user_content = f"{context_section.strip()}\n\n{user_question_section}"
                logger.debug(f"✅ Prompt template: KB context (Our Data's) included in user message ({len(context_section)} chars)")
            else:
                user_content = user_question_section
                logger.warning("⚠️ Prompt template: No KB context in prompt; answer may be generic")
            
            # Set system content (rules only, no KB data)
            system_content = system_section
            logger.debug(f"✅ Prompt template: System message contains rules only ({len(system_content)} chars)")
    
    # Add system message
    if system_content:
        messages.append({
            "role": "system",
            "content": system_content
        })
    elif question_lang == "tamil":
        # Add strong system message for Tamil responses if no system content
        messages.append({
            "role": "system",
            "content": """You are a professional tax assistant for Indian taxation and GST.

CRITICAL LANGUAGE REQUIREMENT:
- When the user asks in Tamil (தமிழ்), you MUST respond ENTIRELY in Tamil language
- Write your complete answer using Tamil script
- Do NOT respond in English if the question is in Tamil
- Provide detailed, comprehensive answers in Tamil
- Use proper Tamil grammar and vocabulary
- If technical terms are needed, use Tamil translations with English in parentheses

Your response must be 100% in Tamil when the question is in Tamil."""
        })
    
    # Debug logging for computation template prompts
    if "REQUIRED RESPONSE FORMAT" in prompt_text or "Formula Used" in prompt_text:
        logger.info(f"🔍 [COMPUTATION DEBUG] Prompt contains computation format instructions")
        logger.info(f"🔍 [COMPUTATION DEBUG] Full prompt length: {len(prompt_text)}")
        logger.info(f"🔍 [COMPUTATION DEBUG] User content length: {len(user_content)}")
        logger.info(f"🔍 [COMPUTATION DEBUG] User content preview: {user_content[:500]}")
        logger.info(f"🔍 [COMPUTATION DEBUG] Contains 'REQUIRED RESPONSE FORMAT': {'REQUIRED RESPONSE FORMAT' in user_content}")
        logger.info(f"🔍 [COMPUTATION DEBUG] Contains 'Formula Used': {'Formula Used' in user_content}")
        logger.info(f"🔍 [COMPUTATION DEBUG] Contains 'CRITICAL': {'CRITICAL' in user_content}")
        print(f"[DEBUG] [COMPUTATION] User content being sent to LLM:\n{user_content[:800]}")
    
    # Add user message
    messages.append({"role": "user", "content": user_content})
    
    # Dynamic max token control: reserve space for prompt, cap response to avoid truncation
    approx_prompt_tokens = len(prompt_text) // 4
    available_tokens = max(0, MAX_MODEL_TOKENS - SAFETY_BUFFER - approx_prompt_tokens)
    max_tokens = max(700, min(2000, available_tokens))  # Production: min 700, cap 2000 for full answers

    data = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,  # Stable configuration for consistent RAG answers
        "max_tokens": max_tokens
    }

    # Retry logic for transient errors
    resp = None
    response_data = None
    ttft_ms = 0
    
    for attempt in range(MAX_RETRIES):
        try:
            # Track TTFT (Time To First Token) - measure time from request start to response received
            llm_request_start = time.time()
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=timeout
            )
            llm_request_end = time.time()
            ttft_ms = int((llm_request_end - llm_request_start) * 1000)

            # Non-JSON response check
            try:
                response_data = resp.json()
            except (ValueError, requests.exceptions.JSONDecodeError) as json_error:
                logger.error(f"❌ LLM returned non-JSON response. Status: {resp.status_code}, Text: {resp.text[:500]}")
                raise HTTPException(
                    status_code=502,
                    detail=f"LLM returned non-JSON response: {resp.text[:200]}"
                )

            # Check if we got a retryable error
            if not resp.ok:
                error_detail = "Unknown error"
                try:
                    error_json = response_data if isinstance(response_data, dict) else {}
                    error_detail = error_json.get("error", {}).get("message", resp.text) if isinstance(error_json.get("error"), dict) else resp.text
                except:
                    error_detail = resp.text
                
                # Check if this is a retryable error
                status_code = int(resp.status_code)  # Ensure it's an integer
                if status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES - 1:
                    # Calculate exponential backoff delay
                    delay = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
                    # Use debug level to avoid cluttering terminal with retry messages
                    logger.debug(
                        f"OpenRouter API error {status_code} (attempt {attempt + 1}/{MAX_RETRIES}): {error_detail[:100]}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                    continue  # Retry the request
                else:
                    # Non-retryable error or max retries reached
                    msg = f"OpenRouter API error {status_code}: {error_detail}".replace("errror", "error")
                    if attempt == MAX_RETRIES - 1:
                        msg += f" (after {MAX_RETRIES} attempts)"
                    logger.error(f"❌ {msg}")
                    raise HTTPException(status_code=502, detail=msg)
            
            # Success - break out of retry loop
            break
            
        except HTTPException:
            # Re-raise HTTP exceptions immediately (non-retryable)
            raise
        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES - 1:
                delay = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
                logger.debug(f"LLM request timeout (attempt {attempt + 1}/{MAX_RETRIES}). Retrying in {delay}s...")
                time.sleep(delay)
                continue
            else:
                logger.error(f"❌ LLM request timeout after {timeout} seconds (after {MAX_RETRIES} attempts)")
                raise HTTPException(status_code=504, detail=f"LLM timeout after {timeout} seconds")
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                delay = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
                logger.debug(f"Network error (attempt {attempt + 1}/{MAX_RETRIES}): {str(e)[:100]}. Retrying in {delay}s...")
                time.sleep(delay)
                continue
            else:
                logger.error(f"❌ Network error calling LLM after {MAX_RETRIES} attempts: {e}")
                raise HTTPException(status_code=500, detail=f"Network error: {str(e)}")
    
    # Verify we have a successful response
    if resp is None or not resp.ok or response_data is None:
        error_detail = "Request failed after all retries"
        if resp is not None:
            try:
                error_json = response_data if isinstance(response_data, dict) else {}
                error_detail = error_json.get("error", {}).get("message", resp.text) if isinstance(error_json.get("error"), dict) else resp.text
            except:
                error_detail = resp.text if resp else "No response received"
        msg = f"OpenRouter API error: {error_detail} (after {MAX_RETRIES} attempts)".replace("errror", "error")
        logger.error(f"❌ {msg}")
        raise HTTPException(status_code=502, detail=msg)
    
    # Process successful response
    if "choices" not in response_data or not response_data["choices"]:
        logger.error("❌ Invalid response format from OpenRouter - no choices found. Response: %s", str(response_data)[:500])
        raise HTTPException(
            status_code=502,
            detail=f"Invalid LLM response: No choices in response."
        )

    # Safely extract message content
    try:
        first_choice = response_data["choices"][0]
        if not first_choice:
            raise HTTPException(status_code=502, detail="Empty choice in LLM response")
        
        message_obj = first_choice.get("message")
        if not message_obj:
            raise HTTPException(status_code=502, detail="No message object in LLM response choice")
        
        message_content = message_obj.get("content") if isinstance(message_obj, dict) else ""
        if message_content is None:
            message_content = ""
    except HTTPException:
        raise
    except (KeyError, IndexError, AttributeError) as e:
        logger.error("❌ Error parsing OpenRouter response: %s", str(e))
        raise HTTPException(status_code=502, detail=f"Error parsing LLM response: {str(e)}")
    
    usage = response_data.get("usage", {}) or {}
    
    # Ensure message_content is a string
    if not isinstance(message_content, str):
        message_content = str(message_content) if message_content else ""
    
    # Clean up common token artifacts
    if message_content:
        message_content = message_content.replace("BOS", "").replace("EOS", "").strip()
    
    result = {
        "content": message_content or "",
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
            "completion_tokens": usage.get("completion_tokens", 0) or 0,
            "total_tokens": usage.get("total_tokens", (usage.get("prompt_tokens", 0) or 0) + (usage.get("completion_tokens", 0) or 0)) or 0,
        },
        "model": response_data.get("model") or model,
        "id": response_data.get("id"),
        "ttft_ms": ttft_ms,
    }
    
    return result

