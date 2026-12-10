from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import shared_utils.llm.client as client_module
from shared_utils.llm.client import LLMClient, _request_slot
from shared_utils.llm.config import parse_llm_config
from shared_utils.llm.http import HttpResult, LLMTransportError


def _config(*, max_retries: int = 2):
    return parse_llm_config(
        {
            "name": "network-retry-test",
            "provider": "openai_compatible",
            "client": {
                "base_url": "https://api.openai.com/v1",
                "max_retries": max_retries,
                "retry_backoff_seconds": 0.1,
                "retry_max_backoff_seconds": 0.2,
                "retry_jitter_seconds": 0,
            },
            "endpoints": {"chat_completions": "/chat/completions"},
            "model": {"name": "gpt-test"},
            "generation_defaults": {"max_tokens": 8},
            "experiment_defaults": {"max_concurrency": 1},
        }
    )


class LLMNetworkRetryTests(unittest.TestCase):
    def test_transport_failures_retry_then_succeed(self) -> None:
        client = LLMClient(_config())
        success = HttpResult(200, {}, {"ok": True}, 0.01)
        side_effects = [
            http.client.RemoteDisconnected("first"),
            http.client.RemoteDisconnected("second"),
            success,
        ]
        with mock.patch.object(client_module, "request_json", side_effect=side_effects):
            with mock.patch.object(client_module.time, "sleep") as sleep:
                result = client._request_with_retries("GET", "https://api.openai.com/v1/models")
        self.assertEqual(result.status, 200)
        self.assertEqual(result.attempts, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.1, 0.2])

    def test_retry_exhaustion_records_attempt_count_and_underlying_error(self) -> None:
        client = LLMClient(_config())
        failure = http.client.RemoteDisconnected("proxy closed the connection")
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "trace.jsonl"
            with mock.patch.dict(os.environ, {"SHARED_LLM_TRACE_JSONL": str(trace_path)}):
                with mock.patch.object(client_module, "request_json", side_effect=failure):
                    with mock.patch.object(client_module.time, "sleep"):
                        with self.assertRaises(LLMTransportError) as raised:
                            client.generate("hello")
            self.assertEqual(raised.exception.attempts, 3)
            self.assertIsInstance(raised.exception.last_error, http.client.RemoteDisconnected)
            trace = json.loads(trace_path.read_text(encoding="utf-8").strip())
            self.assertEqual(trace["http_attempts"], 3)
            self.assertEqual(trace["error_type"], "RemoteDisconnected")
            self.assertIn("request failed after 3 attempts", trace["error"])

    def test_http_500_retries_but_http_400_does_not(self) -> None:
        client = LLMClient(_config())
        server_error = HttpResult(500, {}, {"error": "temporary"}, 0.01)
        success = HttpResult(200, {}, {"ok": True}, 0.01)
        with mock.patch.object(client_module, "request_json", side_effect=[server_error, success]):
            with mock.patch.object(client_module.time, "sleep"):
                result = client._request_with_retries("GET", "https://api.openai.com/v1/models")
        self.assertEqual(result.attempts, 2)

        bad_request = HttpResult(400, {}, {"error": "bad request"}, 0.01)
        with mock.patch.object(client_module, "request_json", return_value=bad_request) as request:
            result = client._request_with_retries("GET", "https://api.openai.com/v1/models")
        self.assertEqual(result.attempts, 1)
        request.assert_called_once()

    def test_equivalent_clients_share_configured_concurrency_limiter(self) -> None:
        config = _config()
        self.assertEqual(config.max_concurrency, 1)
        self.assertIs(_request_slot(config), _request_slot(config))


if __name__ == "__main__":
    unittest.main()
