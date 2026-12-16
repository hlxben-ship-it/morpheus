"""One chat turn on an OpenRouter model, for Dreamforge (Glia seed dreamforge_chat_model).

The key comes from the browser with each request. It is used for this one call and appears in no file, log or error.
Every call costs the user credit, so nothing here retries or falls back to another model.
"""
import base64
import json
import re
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image

URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT = 180
MAX_TOKENS = 8000  # an answer needs a few hundred; the rest is room for the model's own thinking
PICTURE_SIDE = 1024
TYPES = {"string": str, "integer": int, "array": list, "boolean": bool, "number": (int, float)}


class ModelError(ValueError):
    """What went wrong, worded for the user. A ValueError, so the server shows it without a traceback."""


def picture_url(path: Path) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
        out = BytesIO()
        img.save(out, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def strict_schema(schema: dict) -> dict:
    """The schema as strict mode wants it, at every level: no extra fields, no maxItems (not every provider takes it)."""
    out = {k: v for k, v in schema.items() if k != "maxItems"}
    if isinstance(out.get("items"), dict):
        out["items"] = strict_schema(out["items"])
    if "properties" in out:
        out |= {"properties": {k: strict_schema(v) for k, v in out["properties"].items()}, "additionalProperties": False}
    return out


def fits(value, rule: dict) -> bool:
    """Does the value match its schema rule? Objects and lists are checked all the way down."""
    kind = rule.get("type", "string")
    if kind == "object":
        return isinstance(value, dict) and all(k in value and fits(value[k], rule["properties"][k]) for k in rule.get("required", []))
    if not isinstance(value, TYPES[kind]) or (kind in ("integer", "number") and isinstance(value, bool)):
        return False
    if "enum" in rule and value not in rule["enum"]:
        return False
    return kind != "array" or all(fits(v, rule.get("items") or {}) for v in value)


def body(model: str, message: str, pictures: list, system: str, schema: dict, max_tokens: int = MAX_TOKENS) -> dict:
    content = [{"type": "text", "text": message}]
    for p in pictures:  # named, because the message speaks of them by file name
        content += [{"type": "text", "text": f"{p.name}:"}, {"type": "image_url", "image_url": {"url": picture_url(p)}}]
    return {"model": model, "max_tokens": max_tokens, "reasoning": {"effort": "low"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True, "schema": strict_schema(schema)}},
            "provider": {"require_parameters": True}}  # only providers that know the answer format


def explain(status, error, label: str) -> str:
    """OpenRouter's error in words the user can act on. Branches on status and limit_source, as its docs advise."""
    error = error if isinstance(error, dict) else {}
    meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    source, text = str(meta.get("limit_source") or ""), str(error.get("message") or "").strip()[:300]
    if status == 401:
        return "OpenRouter refused the key: it is wrong, expired or was deleted. Enter a new one under Key."
    if source == "openrouter_in_flight_budget":
        return "OpenRouter is still settling your last requests. Wait a moment and send it again."
    if source == "openrouter_credits":
        return "Your OpenRouter account has too little credit for this request."
    if source == "openrouter_key_limit" or (status in (402, 403) and re.search(r"limit|budget", text, re.I)):
        return f"The spending limit of your OpenRouter key is used up. ({text})" if text else "The spending limit of your OpenRouter key is used up."
    if status == 402:
        return "Your OpenRouter account has too little credit for this request."
    if status == 403:
        return f"OpenRouter refused the request: {text or 'not allowed'}"
    if status == 404:
        return f"OpenRouter has no provider for {label} right now. Pick another model or try later."
    if status == 408:
        return f"{label} took too long to answer. Please send it again."
    if status == 429:
        return f"{label} gets too many requests right now. Wait a moment and send it again."
    return f"OpenRouter error{f' {status}' if status else ''}: {text or 'no details'}"


def read_answer(data, schema: dict, label: str) -> dict:
    """The answer object from a response, checked: not every provider enforces the schema."""
    data = data if isinstance(data, dict) else {}
    choice = (data.get("choices") or [{}])[0]
    error = data.get("error") or choice.get("error")
    if error:  # a 200 can still carry an error
        raise ModelError(explain(error.get("code") if isinstance(error, dict) else None, error, label))
    if choice.get("finish_reason") == "length":
        raise ModelError(f"{label}'s answer was cut off. Please send it again.")
    message = choice.get("message") or {}
    said = str(message.get("content") or "").strip()[:400]  # a refusal often comes as plain text: show the model's own words
    bad = ModelError(f"{label} gave an answer Dreamforge can't use. Send it again or pick another model."
                     + (f" It wrote: {said}" if said else " It wrote nothing."))
    if choice.get("finish_reason") == "content_filter":
        raise ModelError(f"{label}'s provider stopped the answer with its content filter." + (f" It wrote: {said}" if said else ""))
    if message.get("refusal"):
        raise ModelError(f"{label} declined: {str(message['refusal'])[:300]}")
    try:
        answer = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", message.get("content") or ""))
    except (TypeError, ValueError):
        raise bad from None
    if not isinstance(answer, dict):
        raise bad
    if not fits(answer, schema):
        raise bad
    if answer.get("action") in ("generate", "edit") and not answer["prompt"].strip():
        raise bad
    return answer


def fetch(request, deadline: float) -> bytes:
    """The whole response, within the deadline: OpenRouter may trickle keep-alives, which never hit a socket timeout."""
    with urllib.request.urlopen(request, timeout=TIMEOUT) as r:
        parts = []
        while chunk := r.read1(65536):
            parts.append(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError
        return b"".join(parts)


def ask_openrouter(model: dict, key: str, message: str, pictures: list, system: str, schema: dict,
                   max_tokens: int = MAX_TOKENS) -> dict:
    """model is an entry of dreamforge.json's chat_models. Returns the answer object or raises ModelError."""
    label, key = model["label"], str(key or "").strip()
    if not key:
        raise ModelError(f"{label} needs your OpenRouter key. Enter it under Key.")
    if not re.fullmatch(r"[\x21-\x7e]+", key):  # would fail as a header, with the key in the error text
        raise ModelError("That doesn't look like an OpenRouter key. Enter it again under Key.")
    request = urllib.request.Request(URL, json.dumps(body(model["id"], message, pictures, system, schema, max_tokens)).encode(),
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        data = json.loads(fetch(request, time.monotonic() + TIMEOUT))
        return read_answer(data, schema, label)
    except ModelError as e:
        problem = str(e)
    except urllib.error.HTTPError as e:
        try:
            error = json.loads(e.read()).get("error")
        except Exception:
            error = None
        problem = explain(e.code, error, label)
    except TimeoutError:
        problem = explain(408, None, label)
    except urllib.error.URLError as e:
        problem = explain(408, None, label) if isinstance(e.reason, TimeoutError) else "OpenRouter can't be reached. Is the internet up?"
    except ValueError:
        problem = f"OpenRouter's response for {label} was not readable. Please send it again."
    except OSError:
        problem = "The connection to OpenRouter broke off. Please send it again."
    raise ModelError(problem.replace(key, "…"))
