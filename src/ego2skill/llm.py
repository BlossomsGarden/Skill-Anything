"""Validate DeepSeek configuration and serve isolated Chat Completions requests."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import math
import mimetypes
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[2]
EFFORTS = frozenset({"low", "high", "max"})
CONFIG_KEYS = frozenset({
    "provider", "deepseek", "reconstruction", "hand_scale", "orchestration", "grasping",
})
MODEL_ROUTE = re.compile(
    r"(?:deepseek-[A-Za-z0-9][A-Za-z0-9._-]*|"
    r"(?:gigaai-sub2api-deepseek/)?dsv41(?:fast|ultra|-official)?)"
)
SENSITIVE_FIELDS = frozenset({
    "api_key", "auth", "auth_source", "authorization", "base_url",
    "bearer", "client_secret", "credential", "credentials",
    "credentials_file", "endpoint", "headers", "password", "secret", "token",
})


class LLMError(RuntimeError):
    """Invalid configuration or an unsuccessful model request."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


def endpoint() -> str:
    """Return the runtime DeepSeek gateway URL without trailing slashes.

    The gateway must be HTTPS or an HTTP loopback address. Authentication,
    query parameters, and fragments are never permitted in the URL.

    Returns:
        The configured gateway URL with trailing slashes removed.

    Raises:
        LLMError: The environment variable is absent or the URL is unsafe.
    """
    value = os.environ.get("DEEPSEEK_BASE_URL", "")
    if not value or any(character.isspace() or ord(character) < 32 for character in value) or "\\" in value:
        raise LLMError("DEEPSEEK_BASE_URL must be a valid HTTPS or loopback HTTP URL")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise LLMError("Invalid DEEPSEEK_BASE_URL") from exc
    if (parsed.scheme not in {"http", "https"} or not hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment or "?" in value or "#" in value):
        raise LLMError("DEEPSEEK_BASE_URL must not contain authentication, query, or fragment")
    if port is not None and port < 1:
        raise LLMError("Invalid DEEPSEEK_BASE_URL port")
    if parsed.scheme == "http":
        try:
            loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            loopback = hostname.lower() == "localhost"
        if not loopback:
            raise LLMError("HTTP DEEPSEEK_BASE_URL must use a loopback address")
    return value.rstrip("/")


def _reject_sensitive(value: object, location: str = "config") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LLMError(f"{location} contains a non-string key")
            normalized = key.lower().replace("-", "_")
            compact = normalized.replace("_", "")
            if (normalized in SENSITIVE_FIELDS or
                    normalized.endswith(("_api_key", "_base_url", "_endpoint", "_token", "_secret",
                                         "_secret_key", "_password", "_credential", "_credentials",
                                         "_authorization")) or
                    compact.endswith(("apikey", "accesstoken", "refreshtoken", "clientsecret",
                                      "secretkey", "password"))):
                raise LLMError(f"Sensitive configuration field is forbidden: {location}.{key}")
            _reject_sensitive(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_sensitive(item, f"{location}[{index}]")


def validate_configuration(config: dict) -> dict:
    """Validate a configuration before use or copying into a run directory.

    Args:
        config: Parsed JSON configuration, including the DeepSeek provider.

    Returns:
        The validated configuration with the provider explicitly set.

    Raises:
        LLMError: Unknown fields, provider, model, effort, timeout, or sensitive
            fields are invalid.
    """
    if not isinstance(config, dict):
        raise LLMError("LLM configuration must be a JSON object")
    _reject_sensitive(config)
    unknown = config.keys() - CONFIG_KEYS
    if unknown:
        raise LLMError(f"Unsupported top-level configuration fields: {', '.join(sorted(unknown))}")
    if config.get("provider") != "deepseek":
        raise LLMError("LLM provider must be deepseek")
    deepseek = config.get("deepseek")
    if not isinstance(deepseek, dict):
        raise LLMError("deepseek must be a configuration object")
    for section in ("deepseek", "reconstruction", "orchestration", "grasping"):
        options = config.get(section)
        if options is None:
            continue
        if not isinstance(options, dict):
            raise LLMError(f"{section} must be a configuration object")
        for name in ("requests_per_turn", "max_tokens"):
            if name in options and (type(options[name]) is not int or options[name] < 1):
                raise LLMError(f"{section}.{name} must be a positive integer")
        if options.get("provider", "deepseek") != "deepseek":
            raise LLMError(f"Unsupported {section} provider")
        model = options.get("model")
        if section == "deepseek" or "model" in options:
            if not isinstance(model, str) or MODEL_ROUTE.fullmatch(model) is None:
                raise LLMError(f"{section}.model must be an allowed DeepSeek route")
        effort = options.get("reasoning_effort")
        if section == "deepseek" or "reasoning_effort" in options:
            if not isinstance(effort, str) or effort not in EFFORTS:
                raise LLMError(f"{section}.reasoning_effort must be one of {', '.join(sorted(EFFORTS))}")
        timeout = options.get("timeout_seconds")
        if section == "deepseek" or "timeout_seconds" in options:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
                raise LLMError(f"{section}.timeout_seconds must be positive and finite")
    return config


def configuration(path: str | Path | None = None) -> dict:
    """Load and validate a DeepSeek configuration from path, env, or example.

    Args:
        path: Explicit JSON file, overriding `EGO2SKILL_CONFIG`.

    Returns:
        A validated configuration dictionary.
    """
    source = Path(path or os.environ.get("EGO2SKILL_CONFIG") or ROOT / "config/llm.example.json")
    return validate_configuration(json.loads(source.read_text()))


def chat(prompt: str, images=(), provider: str | None = None, config: dict | None = None) -> dict:
    """Send one multimodal request through the runtime Chat Completions gateway.

    Args:
        prompt: User request for the model.
        images: Local images attached to the user request.
        provider: Optional provider override; only `deepseek` is supported.
        config: Optional parsed configuration, validated before any request.

    Returns:
        Provider, model, reasoning effort, and final text.

    Raises:
        LLMError: Invalid input, missing runtime credentials, or gateway failure.
    """
    settings = validate_configuration(config) if config is not None else configuration()
    if provider is not None and provider != settings["provider"]:
        raise LLMError("Unsupported provider: " + str(provider))
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMError("A nonempty prompt is required")
    if os.environ.get("DEMO2SKILL_GATEWAY_SOCKET"):
        raise LLMError("The Magpie bridge supports agent Messages only, not standalone chat()")
    gateway = endpoint()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMError("DEEPSEEK_API_KEY is required at runtime")
    content = [{"type": "text", "text": prompt}]
    for image in images:
        path = Path(image)
        mime_type, _ = mimetypes.guess_type(path.name)
        if mime_type is None or not mime_type.startswith("image/"):
            raise LLMError(f"Unsupported image type: {path}")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}})
    options = settings["deepseek"]
    payload = {
        "model": options["model"],
        "reasoning_effort": options["reasoning_effort"],
        "messages": [{"role": "user", "content": content}],
    }
    request = Request(
        gateway + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(_NoRedirect).open(request, timeout=options["timeout_seconds"]) as response:
            completion = json.load(response)
    except HTTPError as exc:
        raise LLMError(f"DeepSeek gateway returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise LLMError(f"DeepSeek gateway request failed: {type(exc).__name__}") from exc
    try:
        answer = completion["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("DeepSeek gateway response has no assistant content") from exc
    if not isinstance(answer, str) or not answer.strip():
        raise LLMError("Empty DeepSeek response")
    return dict(provider="deepseek", model=options["model"],
                reasoning_effort=options["reasoning_effort"], text=answer.strip())


def json_answer(text: str) -> dict:
    """Parse one JSON object with unique keys and finite JSON numbers.

    Only an unadorned object or a single complete `json` code fence is valid.

    Raises:
        ValueError: The answer has extra content, duplicate keys, or nonfinite
            numbers.
    """
    text = text.strip()
    if text.startswith("```"):
        fence = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL | re.IGNORECASE)
        if fence is None:
            raise ValueError("Expected one complete JSON code fence")
        text = fence.group(1)

    def unique_pairs(pairs):
        answer = {}
        for key, value in pairs:
            if key in answer:
                raise ValueError(f"Duplicate JSON key: {key}")
            answer[key] = value
        return answer

    def finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Nonfinite JSON number")
        return number

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    result = json.loads(
        text,
        object_pairs_hook=unique_pairs,
        parse_float=finite_number,
        parse_constant=invalid_constant,
    )
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def infer(prompt: str, images, output, provider: str | None = None, refresh: bool = False) -> dict:
    """Return one JSON answer, reusing a matching cached answer when available.

    Args:
        prompt: Request whose answer must be a JSON object.
        images: Local images included in the request and cache fingerprint.
        output: JSON response cache path.
        provider: Optional DeepSeek provider override.
        refresh: Force a new request even if a matching cache exists.

    Returns:
        The parsed JSON answer object.
    """
    settings = configuration()
    if provider is not None and provider != settings["provider"]:
        raise LLMError("Unsupported provider: " + str(provider))
    output = Path(output)
    image_paths = tuple(Path(image) for image in images)
    fingerprint = hashlib.sha256(
        prompt.encode("utf-8")
        + json.dumps(settings["deepseek"], sort_keys=True).encode("utf-8")
        + hashlib.sha256(endpoint().encode("utf-8")).digest()
        + b"".join(path.read_bytes() for path in image_paths)
    ).hexdigest()
    if output.exists() and not refresh:
        cached = json.loads(output.read_text())
        if cached.get("fingerprint") == fingerprint and cached.get("provider") == "deepseek":
            return cached["answer"]
    response = chat(prompt, image_paths, provider="deepseek", config=settings)
    answer = json_answer(response["text"])
    response.update(fingerprint=fingerprint, answer=answer)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
    return answer
