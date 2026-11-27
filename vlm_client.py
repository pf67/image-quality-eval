"""OpenAI-compatible multimodal VLM client for automated image quality evaluation.

Features:
- /v1/chat/completions with Bearer & x-api-key headers
- Automatic fallback if endpoint rejects chat_template_kwargs.enable_thinking
- Robust balanced-JSON extraction from content OR reasoning_content
- /v1/models endpoint probing
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable

from PIL import Image

DEFAULT_ENDPOINT = os.getenv("IQE_VLM_ENDPOINT", "http://127.0.0.1:18080")
DEFAULT_MODEL = os.getenv("IQE_VLM_MODEL", "local")
DEFAULT_API_KEY = os.getenv("IQE_VLM_API_KEY", "")


def normalize_chat_endpoint(endpoint: str) -> str:
    cleaned = (endpoint or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("VLM endpoint is empty")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return cleaned + "/chat/completions"
    after_scheme = cleaned.split("://", 1)[-1]
    if "/" not in after_scheme:
        return cleaned + "/v1/chat/completions"
    return cleaned + "/chat/completions"


def models_url_from_endpoint(endpoint: str) -> str:
    cleaned = (endpoint or "").strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    if not cleaned.endswith("/v1"):
        cleaned += "/v1"
    return cleaned + "/models"


def image_to_base64_jpeg(img: Image.Image, quality: int = 88, max_side: int = 1280) -> str:
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _iter_json_spans(text: str) -> Iterable[tuple[int, int, str]]:
    n = len(text)
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        in_str = False
        escape = False
        for j in range(i, n):
            c = text[j]
            if escape:
                escape = False
                continue
            if c == "\\" and in_str:
                escape = True
                continue
            if c == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield i, j + 1, text[i : j + 1]
                    break


def extract_last_json(text: str, required_key: str) -> dict[str, Any] | None:
    """Return the last top-level (non-nested) valid JSON object containing `required_key`."""
    if not text:
        return None
    matches: list[tuple[int, int, dict[str, Any]]] = []
    for start, end, span in _iter_json_spans(text):
        try:
            obj = json.loads(span)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and required_key in obj:
            matches.append((start, end, obj))
    if not matches:
        return None
    # Filter out nested sub-objects (e.g. per_object items that also carry a `scores` key)
    top_level = [
        (s, e, o)
        for s, e, o in matches
        if not any(os_ <= s and e <= oe_ and (os_, oe_) != (s, e) for os_, oe_, _ in matches)
    ]
    return top_level[-1][2] if top_level else matches[-1][2]


def probe_endpoint(endpoint: str, api_key: str = "", timeout_s: int = 8) -> dict[str, Any]:
    url = models_url_from_endpoint(endpoint)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
        return {"ok": True, "url": url, "models": models}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "url": url, "error": str(exc), "models": []}


class VLMClient:
    """OpenAI-compatible multimodal judge client."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        api_key: str = DEFAULT_API_KEY,
        timeout: int = 180,
        think: bool = False,
        temperature: float = 0.0,
    ) -> None:
        self.endpoint = endpoint
        self.url = normalize_chat_endpoint(endpoint)
        self.model = model
        self.api_key = api_key or ""
        self.timeout = int(timeout)
        self.think = bool(think)
        self.temperature = float(temperature)
        self._no_template = False

    def call(
        self,
        images_b64: list[str],
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1600,
    ) -> tuple[str, str]:
        user_content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
            for b in images_b64
        ]
        user_content.append({"type": "text", "text": prompt})

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if not self.think and not self._no_template:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["x-api-key"] = self.api_key

        def _post(body_dict: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                self.url,
                data=json.dumps(body_dict, ensure_ascii=False).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))

        try:
            resp_data = _post(payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            if exc.code == 400 and "chat_template" in body and not self._no_template:
                self._no_template = True
                fallback_payload = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
                resp_data = _post(fallback_payload)
            else:
                raise RuntimeError(f"HTTP {exc.code}: {body[:300]}") from exc

        msg = resp_data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        return content, reasoning

    def ask_json(
        self,
        images_b64: list[str],
        prompt: str,
        required_key: str = "scores",
        system_prompt: str = "",
        max_tokens: int = 1600,
        retries: int = 3,
        on_log: Callable[[str], None] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Invoke VLM and parse the final JSON object with retries."""
        suffix = ""
        last_err = ""
        last_content = ""
        last_reasoning = ""
        t0 = time.perf_counter()

        for attempt in range(1, retries + 1):
            try:
                content, reasoning = self.call(
                    images_b64=images_b64,
                    prompt=prompt + suffix,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                )
                last_content, last_reasoning = content, reasoning
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                if on_log:
                    on_log(f"VLM attempt {attempt}/{retries} failed: {last_err}")
                if attempt < retries:
                    time.sleep(min(2.0 * attempt, 5.0))
                continue

            obj = extract_last_json(content, required_key) or extract_last_json(reasoning, required_key)
            if obj is not None:
                return obj, {
                    "ok": True,
                    "attempts": attempt,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "raw_content": content[:2000],
                }
            last_err = f"Missing required JSON key '{required_key}'"
            suffix = (
                "\n\n【格式修正】请立即停止冗长分析，仅输出一个合法 JSON 对象（不要 markdown 代码块外多余文字），"
                f"必须包含键 \"{required_key}\"。"
            )

        return None, {
            "ok": False,
            "attempts": retries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": last_err,
            "raw_content": last_content[:1200],
            "raw_reasoning": last_reasoning[:600],
        }
