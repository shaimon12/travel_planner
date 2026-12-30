import os
import json
import re
import hashlib
import logging
from typing import List, Dict, Any, Optional
from fastapi import HTTPException
from app.core.config import settings

logger = logging.getLogger("services.llm")

DEFAULT_LLM_TIMEOUT = 25.0
ANALYTICS_LLM_TIMEOUT = 10.0
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_RETRIES_PER_PROVIDER = 1  # 1 retry = max 2 attempts per provider


def get_api_key() -> str:
    """Retrieves OpenRouter / OpenAI SDK API key from settings or environment."""
    return (
        getattr(settings, "OPENROUTER_API_KEY", "")
        or os.getenv("OPENROUTER_API_KEY", "")
        or getattr(settings, "OPENAI_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
        or getattr(settings, "GEMINI_API_KEY", "")
        or os.getenv("GEMINI_API_KEY", "")
    ).strip()


def get_base_url() -> str:
    """Retrieves OpenRouter / OpenAI-compatible API base URL."""
    return (
        getattr(settings, "OPENROUTER_BASE_URL", "")
        or os.getenv("OPENROUTER_BASE_URL", "")
        or getattr(settings, "OPENAI_BASE_URL", "")
        or os.getenv("OPENAI_BASE_URL", "")
        or "https://openrouter.ai/api/v1"
    ).strip()


def get_model_name(override: Optional[str] = None) -> str:
    """Resolves model name, defaulting to 'openrouter/free' for auto-routing zero-cost inference."""
    if override and override.strip():
        return override.strip()
    return (
        getattr(settings, "PRIMARY_MODEL", "")
        or os.getenv("PRIMARY_MODEL", "")
        or getattr(settings, "LLM_MODEL", "")
        or os.getenv("LLM_MODEL", "")
        or "openrouter/free"
    ).strip()


def get_groq_api_key() -> str:
    """Retrieves optional Groq free-tier API key from settings or environment."""
    return (
        getattr(settings, "GROQ_API_KEY", "")
        or os.getenv("GROQ_API_KEY", "")
    ).strip()


def get_groq_base_url() -> str:
    """Retrieves Groq OpenAI-compatible API base URL."""
    return (
        getattr(settings, "GROQ_BASE_URL", "")
        or os.getenv("GROQ_BASE_URL", "")
        or DEFAULT_GROQ_BASE_URL
    ).strip()


def get_groq_model_name() -> str:
    """Resolves Groq model name, defaulting to 'llama-3.3-70b-versatile'."""
    return (
        getattr(settings, "GROQ_MODEL", "")
        or os.getenv("GROQ_MODEL", "")
        or DEFAULT_GROQ_MODEL
    ).strip()


def _provider_headers(base_url: str, is_byok: bool = False) -> Optional[Dict[str, str]]:
    """Builds optional attribution headers for OpenRouter requests."""
    if "openrouter.ai" in base_url:
        return {
            "HTTP-Referer": "https://github.com/shaimon12/travel_planner",
            "X-Title": "AI Travel Planner Pro (BYOK)" if is_byok else "AI Travel Planner Pro",
        }
    return None


def get_openai_client(timeout: float = DEFAULT_LLM_TIMEOUT):
    """Initializes and returns a server OpenAI client configured for OpenRouter auto-routing."""
    api_key = get_api_key()
    if not api_key:
        return None
    try:
        from openai import OpenAI
        base_url = get_base_url()
        default_headers = _provider_headers(base_url, is_byok=False)
        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=default_headers,
            timeout=timeout,
            max_retries=0,
        )
    except Exception as e:
        logger.error(f"Failed to initialize server OpenAI/OpenRouter client: {e}")
        return None


def get_groq_client(timeout: float = DEFAULT_LLM_TIMEOUT):
    """Initializes and returns a server OpenAI-compatible client configured for Groq."""
    groq_key = get_groq_api_key()
    if not groq_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(
            api_key=groq_key,
            base_url=get_groq_base_url(),
            timeout=timeout,
            max_retries=0,
        )
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        return None


def _build_provider_targets(
    custom_key: str,
    effective_base_url: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    """
    Resolves ordered list of provider targets for a completion request.
    - When BYOK `custom_key` is provided: strictly uses the caller's BYOK configuration.
    - When no BYOK key is provided: tries Groq first if `GROQ_API_KEY` is configured,
      then automatically falls back to OpenRouter (`openrouter/free`).
    """
    if custom_key:
        return [
            {
                "name": "byok",
                "api_key": custom_key,
                "base_url": effective_base_url,
                "model": model_name,
                "headers": _provider_headers(effective_base_url, is_byok=True),
            }
        ]

    targets: List[Dict[str, Any]] = []
    groq_key = get_groq_api_key()
    if groq_key:
        targets.append(
            {
                "name": "groq",
                "api_key": groq_key,
                "base_url": get_groq_base_url(),
                "model": get_groq_model_name(),
                "headers": None,
            }
        )

    openrouter_key = get_api_key()
    if openrouter_key:
        or_base_url = get_base_url()
        targets.append(
            {
                "name": "openrouter",
                "api_key": openrouter_key,
                "base_url": or_base_url,
                "model": model_name,
                "headers": _provider_headers(or_base_url, is_byok=False),
            }
        )

    return targets


def _format_messages(
    prompt: str,
    system_instruction: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Formats system instructions, history, and user prompt into OpenAI messages."""
    messages: List[Dict[str, str]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})

    if history:
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ["assistant", "ai", "model"]:
                messages.append({"role": "assistant", "content": content})
            elif role == "system":
                messages.append({"role": "system", "content": content})
            else:
                messages.append({"role": "user", "content": content})

    messages.append({"role": "user", "content": prompt})
    return messages


def _classify_provider_error(err_msg: str, model_name: str, base_url: str) -> tuple[int, str, bool]:
    """
    Classifies an upstream LLM exception into (http_status, user_detail, should_retry_same_provider).
    Rate limits, auth errors, and 404s do not benefit from retrying the same provider.
    """
    lower = err_msg.lower()
    if "429" in err_msg or "rate" in lower or "quota" in lower:
        return (
            429,
            "AI provider rate limit exceeded. Please retry in a moment or provide your own API key via Settings.",
            False,
        )
    if "401" in err_msg or "auth" in lower or "invalid api key" in lower:
        return (
            502,
            "Authentication Error: The provided API key was rejected by the AI provider.",
            False,
        )
    if "404" in err_msg or "not found" in lower:
        return (
            404,
            f"Model Not Found (404): The model '{model_name}' was not found on '{base_url}'.",
            False,
        )
    if "timeout" in lower or "timed out" in lower:
        return (
            502,
            f"AI provider timed out while generating response (model='{model_name}'). Please try again.",
            True,
        )
    return (
        502,
        f"AI Service Error: {err_msg}",
        True,
    )


def _build_heuristic_analytics(destination: Optional[str] = None) -> Dict[str, Any]:
    """
    Produces deterministic static/heuristic destination analytics as a fast fallback
    so analytics generation never blocks or times out trip creation.
    """
    presets = [
        {
            "visitors": "3.4M",
            "growth": "+7%",
            "satisfaction": "4.7/5",
            "top_demographic": "Couples & Cultural Explorers",
            "best_month": "May",
        },
        {
            "visitors": "2.8M",
            "growth": "+5%",
            "satisfaction": "4.6/5",
            "top_demographic": "Families & Solo Explorers",
            "best_month": "October",
        },
        {
            "visitors": "4.9M",
            "growth": "+9%",
            "satisfaction": "4.8/5",
            "top_demographic": "Foodies & City Breakers",
            "best_month": "September",
        },
        {
            "visitors": "1.9M",
            "growth": "+6%",
            "satisfaction": "4.5/5",
            "top_demographic": "Adventure & Nature Seekers",
            "best_month": "April",
        },
    ]
    if not destination or not destination.strip():
        return dict(presets[1])

    digest = hashlib.sha256(destination.strip().lower().encode("utf-8")).digest()
    return dict(presets[digest[0] % len(presets)])


def invoke_llm(
    prompt: str,
    system_instruction: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    model: Optional[str] = None,
    x_api_key: Optional[str] = None,
    x_base_url: Optional[str] = None,
    x_model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_LLM_TIMEOUT,
) -> str:
    """
    Invokes LLM with optional multi-turn conversation history and system instructions.
    - Supports BYOK overrides via localized temporary client instantiation (strict zero-trust logging).
    - When no BYOK key is supplied, tries Groq first if `GROQ_API_KEY` is configured and
      automatically falls back to OpenRouter (`openrouter/free`) if Groq fails or rate-limits.
    - Enforces explicit per-attempt timeout (default 25.0s) and max 1 retry (2 attempts) per provider.
    - Raises HTTPException(502/429) if all providers fail or return empty completions.
    """
    custom_key = (x_api_key or api_key or "").strip()
    custom_base_url = (x_base_url or base_url or "").strip()
    effective_base_url = custom_base_url if custom_base_url else get_base_url()
    model_name = get_model_name(x_model_name or model)

    try:
        from openai import OpenAI
    except ImportError:
        return "⚠️ **Dependency Missing:** Please install `openai` via `pip install openai` to use the LLM service."

    targets = _build_provider_targets(custom_key, effective_base_url, model_name)
    if not targets:
        return (
            "⚠️ **API Key Missing:** Please provide a valid `GROQ_API_KEY` or `OPENROUTER_API_KEY` "
            "in `backend/.env` or supply a custom API key via the Advanced Engine Settings (BYOK)."
        )

    messages = _format_messages(prompt, system_instruction=system_instruction, history=history)
    max_attempts = MAX_RETRIES_PER_PROVIDER + 1  # 1 retry = max 2 attempts per provider

    last_status = 502
    last_detail = "AI provider returned an empty response. Please try again in a moment."
    last_served_model = targets[-1]["model"]
    last_finish_reason = None

    for idx, target in enumerate(targets):
        provider_name = target["name"]
        target_model = target["model"]
        target_base_url = target["base_url"]
        has_fallback = idx < len(targets) - 1

        # Zero-trust logging: never log API keys
        logger.info(
            f"Invoking LLM via provider='{provider_name}' "
            f"(model='{target_model}', base_url='{target_base_url}', timeout={timeout}s)"
        )

        try:
            if provider_name == "openrouter":
                client = get_openai_client(timeout=timeout)
            elif provider_name == "groq":
                client = get_groq_client(timeout=timeout)
            else:
                client = OpenAI(
                    api_key=target["api_key"],
                    base_url=target_base_url,
                    default_headers=target["headers"],
                    timeout=timeout,
                    max_retries=0,
                )
            if not client:
                raise RuntimeError(f"Unable to initialize '{provider_name}' client.")
        except Exception as init_err:
            logger.error(f"Failed to initialize '{provider_name}' client: {init_err}")
            last_status = 502
            last_detail = f"Failed to initialize '{provider_name}' client: {init_err}"
            if has_fallback:
                logger.warning(f"Falling back from '{provider_name}' to '{targets[idx + 1]['name']}'.")
                continue
            raise HTTPException(status_code=502, detail=last_detail)

        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    temperature=temperature,
                    timeout=timeout,
                )
            except Exception as e:
                err_msg = str(e)
                status_code, detail_msg, should_retry = _classify_provider_error(
                    err_msg, target_model, target_base_url
                )
                last_status = status_code
                last_detail = detail_msg
                logger.error(
                    f"LLM call failed on provider='{provider_name}' "
                    f"(attempt {attempt + 1}/{max_attempts}, status={status_code}): {err_msg}"
                )
                if not should_retry:
                    break
                continue

            served_model = getattr(response, "model", None) or target_model
            first_choice = response.choices[0] if (response.choices and len(response.choices) > 0) else None
            finish_reason = getattr(first_choice, "finish_reason", None) if first_choice else None
            raw_content = (
                first_choice.message.content
                if (first_choice and getattr(first_choice, "message", None))
                else None
            )
            last_served_model = served_model
            last_finish_reason = finish_reason

            logger.info(
                f"LLM completion response (provider='{provider_name}', attempt {attempt + 1}/{max_attempts}): "
                f"model='{served_model}', finish_reason='{finish_reason}', "
                f"content_length={len(raw_content) if raw_content else 0}"
            )

            if raw_content is not None and raw_content.strip():
                return raw_content.strip()

            logger.warning(
                f"Empty LLM completion received (provider='{provider_name}', attempt {attempt + 1}/{max_attempts}): "
                f"model='{served_model}', finish_reason='{finish_reason}'"
            )
            last_status = 502
            last_detail = (
                f"AI provider '{provider_name}' returned an empty response after {max_attempts} attempts "
                f"(model='{last_served_model}', finish_reason='{last_finish_reason}'). "
                "Please try again in a moment."
            )

        if has_fallback:
            logger.warning(
                f"Provider '{provider_name}' exhausted or failed; "
                f"failing over to '{targets[idx + 1]['name']}'."
            )

    raise HTTPException(status_code=last_status, detail=last_detail)


async def invoke_llm_async(
    prompt: str,
    system_instruction: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    model: Optional[str] = None,
    x_api_key: Optional[str] = None,
    x_base_url: Optional[str] = None,
    x_model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_LLM_TIMEOUT,
) -> str:
    """
    Asynchronous version of invoke_llm using localized openai.AsyncClient instances.
    Supports Groq-first failover to OpenRouter when no BYOK key is supplied,
    enforces explicit per-attempt timeout (default 25.0s), and max 1 retry per provider.
    """
    custom_key = (x_api_key or api_key or "").strip()
    custom_base_url = (x_base_url or base_url or "").strip()
    effective_base_url = custom_base_url if custom_base_url else get_base_url()
    model_name = get_model_name(x_model_name or model)

    try:
        from openai import AsyncClient
    except ImportError:
        return "⚠️ **Dependency Missing:** Please install `openai` via `pip install openai` to use the LLM service."

    targets = _build_provider_targets(custom_key, effective_base_url, model_name)
    if not targets:
        return "⚠️ **API Key Missing:** Please provide a valid API key."

    messages = _format_messages(prompt, system_instruction=system_instruction, history=history)
    max_attempts = MAX_RETRIES_PER_PROVIDER + 1

    last_status = 502
    last_detail = "AI provider returned an empty response. Please try again in a moment."
    last_served_model = targets[-1]["model"]
    last_finish_reason = None

    for idx, target in enumerate(targets):
        provider_name = target["name"]
        target_model = target["model"]
        target_base_url = target["base_url"]
        has_fallback = idx < len(targets) - 1

        logger.info(
            f"Invoking LLM (async) via provider='{provider_name}' "
            f"(model='{target_model}', base_url='{target_base_url}', timeout={timeout}s)"
        )

        async with AsyncClient(
            api_key=target["api_key"],
            base_url=target_base_url,
            default_headers=target["headers"],
            timeout=timeout,
            max_retries=0,
        ) as async_client:
            for attempt in range(max_attempts):
                try:
                    response = await async_client.chat.completions.create(
                        model=target_model,
                        messages=messages,
                        temperature=temperature,
                        timeout=timeout,
                    )
                except Exception as e:
                    err_msg = str(e)
                    status_code, detail_msg, should_retry = _classify_provider_error(
                        err_msg, target_model, target_base_url
                    )
                    last_status = status_code
                    last_detail = detail_msg
                    logger.error(
                        f"Async LLM call failed on provider='{provider_name}' "
                        f"(attempt {attempt + 1}/{max_attempts}, status={status_code}): {err_msg}"
                    )
                    if not should_retry:
                        break
                    continue

                served_model = getattr(response, "model", None) or target_model
                first_choice = response.choices[0] if (response.choices and len(response.choices) > 0) else None
                finish_reason = getattr(first_choice, "finish_reason", None) if first_choice else None
                raw_content = (
                    first_choice.message.content
                    if (first_choice and getattr(first_choice, "message", None))
                    else None
                )
                last_served_model = served_model
                last_finish_reason = finish_reason

                logger.info(
                    f"Async LLM completion response (provider='{provider_name}', attempt {attempt + 1}/{max_attempts}): "
                    f"model='{served_model}', finish_reason='{finish_reason}', "
                    f"content_length={len(raw_content) if raw_content else 0}"
                )

                if raw_content is not None and raw_content.strip():
                    return raw_content.strip()

                logger.warning(
                    f"Empty async LLM completion received (provider='{provider_name}', attempt {attempt + 1}/{max_attempts}): "
                    f"model='{served_model}', finish_reason='{finish_reason}'"
                )
                last_status = 502
                last_detail = (
                    f"AI provider '{provider_name}' returned an empty response after {max_attempts} attempts "
                    f"(model='{last_served_model}', finish_reason='{last_finish_reason}'). "
                    "Please try again in a moment."
                )

        if has_fallback:
            logger.warning(
                f"Async provider '{provider_name}' exhausted or failed; "
                f"failing over to '{targets[idx + 1]['name']}'."
            )

    raise HTTPException(status_code=last_status, detail=last_detail)


def get_destination_analytics(
    prompt: str,
    model: Optional[str] = None,
    x_api_key: Optional[str] = None,
    x_base_url: Optional[str] = None,
    x_model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    destination: Optional[str] = None,
    timeout: float = ANALYTICS_LLM_TIMEOUT,
) -> Dict[str, Any]:
    """
    Invokes LLM expecting a structured JSON destination analytics object.
    Uses a short timeout (default 10.0s) with single-shot execution and immediately
    falls back to static/heuristic analytics on timeout or error so it never blocks
    or times out main trip creation.
    """
    fallback_data = _build_heuristic_analytics(destination)

    custom_key = (x_api_key or api_key or "").strip()
    custom_base_url = (x_base_url or base_url or "").strip()
    effective_base_url = custom_base_url if custom_base_url else get_base_url()
    model_name = get_model_name(x_model_name or model)

    try:
        from openai import OpenAI
    except ImportError:
        return fallback_data

    targets = _build_provider_targets(custom_key, effective_base_url, model_name)
    if not targets:
        return fallback_data

    # Use only the fastest/primary target for analytics with a strict short timeout
    target = targets[0]
    provider_name = target["name"]
    target_model = target["model"]
    target_base_url = target["base_url"]

    try:
        if provider_name == "openrouter":
            client = get_openai_client(timeout=timeout)
        elif provider_name == "groq":
            client = get_groq_client(timeout=timeout)
        else:
            client = OpenAI(
                api_key=target["api_key"],
                base_url=target_base_url,
                default_headers=target["headers"],
                timeout=timeout,
                max_retries=0,
            )
        if not client:
            return fallback_data
    except Exception:
        return fallback_data

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert tourism data analyst. You MUST return ONLY a raw JSON object. "
                "Do NOT include markdown formatting, code block ticks, or any introductory/explanatory text."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    raw_response = ""
    try:
        response = client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.2,
            timeout=timeout,
        )
        served_model = getattr(response, "model", None) or target_model
        first_choice = response.choices[0] if (response.choices and len(response.choices) > 0) else None
        finish_reason = getattr(first_choice, "finish_reason", None) if first_choice else None
        raw_content = (
            first_choice.message.content
            if (first_choice and getattr(first_choice, "message", None))
            else None
        )
        logger.info(
            f"Analytics LLM response (provider='{provider_name}', timeout={timeout}s): "
            f"model='{served_model}', finish_reason='{finish_reason}', "
            f"content_length={len(raw_content) if raw_content else 0}"
        )
        if raw_content is not None and raw_content.strip():
            raw_response = raw_content.strip()
        else:
            logger.warning(
                f"Empty analytics LLM completion from provider='{provider_name}' "
                f"(model='{served_model}', finish_reason='{finish_reason}'); using heuristic fallback."
            )
            return fallback_data
    except Exception as e:
        logger.warning(
            f"Analytics completion failed or timed out after {timeout}s on provider='{provider_name}' ({e}); "
            "falling back to heuristic analytics."
        )
        return fallback_data

    # Markdown and code-fence regex cleaning
    cleaned = raw_response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        cleaned = cleaned[start_idx : end_idx + 1]

    try:
        parsed = json.loads(cleaned)
        for key in ["visitors", "growth", "satisfaction", "top_demographic", "best_month"]:
            if key not in parsed:
                parsed[key] = fallback_data[key]
        return parsed
    except Exception as parse_err:
        logger.warning(f"Failed to parse LLM JSON output ({parse_err}). Cleaned string: '{cleaned}'")
        return fallback_data


# Backwards compatibility aliases matching exact function signatures
invoke_gemini = invoke_llm
invoke_gemini_json = get_destination_analytics
invoke_llm_json = get_destination_analytics
