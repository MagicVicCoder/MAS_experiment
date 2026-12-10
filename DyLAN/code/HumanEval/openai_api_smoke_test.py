#!/usr/bin/env python3
"""Smoke test for OpenAI-compatible chat completions.

Run from the DyLAN HumanEval directory on the lab server:

    cd /data/users/zjj/tracer/experiments/DyLAN/code/HumanEval
    timeout 60 /data/users/zjj/tracer/experiments/DyLAN/.conda_env/bin/python openai_api_smoke_test.py

Configuration is loaded from DyLAN/.env by dylan_env.py:

    OPENAI_API_KEY=...
    OPENAI_API_BASE=https://api.openai.com/v1
    OPENAI_MODEL=gpt-3.5-turbo
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

import dylan_env  # noqa: F401


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-3.5-turbo"


def redact(text):
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        text = text.replace(api_key, "OPENAI_API_KEY_REDACTED")
    return re.sub(r"sk-[A-Za-z0-9_-]+", "sk-REDACTED", text)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Send one short chat completion request using DyLAN/.env."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_API_BASE", DEFAULT_BASE_URL),
        help="OpenAI-compatible API base URL. Defaults to OPENAI_API_BASE or official OpenAI.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
        help="Model name to test. Defaults to OPENAI_MODEL or gpt-3.5-turbo.",
    )
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: ok",
        help="User prompt for the test request.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--engine-endpoint",
        action="store_true",
        help="Use DyLAN's legacy /engines/<model>/chat/completions path.",
    )
    return parser.parse_args()


def build_request(args):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not loaded. Check DyLAN/.env.")

    base_url = args.base_url.rstrip("/")
    if args.engine_endpoint:
        url = f"{base_url}/engines/{args.model}/chat/completions"
        payload = {
            "messages": [{"role": "user", "content": args.prompt}],
            "temperature": 0,
            "max_tokens": 8,
            "n": 1,
        }
    else:
        url = f"{base_url}/chat/completions"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": args.prompt}],
            "temperature": 0,
            "max_tokens": 8,
            "n": 1,
        }

    body = json.dumps(payload).encode("utf-8")
    return urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "dylan-openai-smoke-test",
        },
    )


def print_response(response):
    text = response.read().decode("utf-8", errors="replace")
    data = json.loads(text)
    message = data["choices"][0]["message"]["content"]

    print("request_ok:", True)
    print("http_status:", response.status)
    print("reply:", message)
    if "usage" in data:
        print("usage:", data["usage"])


def main():
    args = parse_args()
    print("base_url:", args.base_url.rstrip("/"))
    print("model:", args.model)
    print("engine_endpoint:", args.engine_endpoint)
    print("api_key_loaded:", bool(os.environ.get("OPENAI_API_KEY")))

    request = build_request(args)
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            print_response(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print("request_ok:", False)
        print("http_status:", exc.code)
        print("error_body:", redact(body[:2000]))
        sys.exit(1)
    except Exception as exc:
        print("request_ok:", False)
        print("error_type:", type(exc).__name__)
        print("error_message:", redact(str(exc)))
        sys.exit(1)


if __name__ == "__main__":
    main()
