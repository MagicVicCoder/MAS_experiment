#!/usr/bin/env python3
import json
import os
import re
import sys
import urllib.error
import urllib.request

import dylan_env  # noqa: F401


BASE_URL = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
MODEL_TEXT = os.getenv("OPENAI_MODELS") or os.getenv("OPENAI_MODEL") or "gpt-3.5-turbo"
MODELS = [model.strip() for model in MODEL_TEXT.split(",") if model.strip()]


def redact(text):
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key:
        text = text.replace(api_key, "OPENAI_API_KEY_REDACTED")
    return re.sub(r"sk-[A-Za-z0-9_-]+", "sk-REDACTED", text)


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not loaded. Check DyLAN/.env.")

    print("base_url:", BASE_URL)
    print("models:", ", ".join(MODELS))
    print("api_key_loaded:", True)

    for model in MODELS:
        data = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "reply ok"}],
                "temperature": 0,
                "max_tokens": 8,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/chat/completions",
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
                print(model, "OK:", body["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(model, "FAIL:", exc.code, redact(body[:500]))
        except Exception as exc:
            print(model, "FAIL:", type(exc).__name__, redact(str(exc)[:500]))


if __name__ == "__main__":
    main()
