"""The completion adapter preserves requests, text, termination evidence and errors offline."""

import os
import sys
import unittest
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import DEFAULT, Mock, call, patch

from constrain.backends import (
    BackendAuthError,
    BackendConnectionError,
    BackendRateLimitError,
    BackendTimeoutError,
    Completion,
)
from constrain.backends.anthropic import AnthropicBackend
from constrain.keyconfig import KeyConfigError


class TestCompletionAdapter(unittest.TestCase):
    def setUp(self) -> None:
        sdk = ModuleType("anthropic")
        sdk.APIConnectionError = type("APIConnectionError", (Exception,), {})
        sdk.APITimeoutError = type("APITimeoutError", (sdk.APIConnectionError,), {})
        sdk.AuthenticationError = type("AuthenticationError", (Exception,), {})
        sdk.RateLimitError = type("RateLimitError", (Exception,), {})
        self.sdk = sdk
        self.client = Mock(spec=["messages"])
        self.create = self.client.messages.create
        self.create.return_value = SimpleNamespace(content=[SimpleNamespace(text="ok")])
        sdk.Anthropic = Mock(return_value=self.client)
        self.enterContext(patch.dict(sys.modules, {"anthropic": sdk}))
        self.enterContext(patch.dict(os.environ, {
            "CONSTRAIN_ANTHROPIC_API_KEY_ENV": "OFFLINE_KEY",
            "ANTHROPIC_API_KEY": "excluded-key",
        }, clear=True))

    def test_injected_client_bypasses_missing_key_and_preserves_history(self) -> None:
        backend = AnthropicBackend(model="test-model", client=self.client, max_tokens=512)
        self.assertIs(backend.client, self.client)
        history = [
            {"role": "user", "content": "Pick a color."},
            {"role": "assistant", "content": "Blue."},
            {"role": "user", "content": "Which shade?"},
        ]
        expected = dict(model="test-model", system="Be precise.", messages=deepcopy(history))
        requests = []

        def record_request(**kwargs):
            requests.append(call(**deepcopy(kwargs)))
            return DEFAULT

        self.create.side_effect = record_request
        backend.complete("Be precise.", history, max_tokens=37)
        backend.complete("Be precise.", history)
        self.assertEqual(requests, [
            call(**expected, max_tokens=37),
            call(**expected, max_tokens=512),
        ])
        self.sdk.Anthropic.assert_not_called()

    def test_resolved_key_and_request_defaults(self) -> None:
        os.environ["OFFLINE_KEY"] = "  fake-key  "
        backend = AnthropicBackend()
        self.sdk.Anthropic.assert_called_once_with(api_key="fake-key")
        result = backend.complete("Answer briefly.", [{"role": "user", "content": "Hi"}])
        self.create.assert_called_once_with(
            model="claude-opus-5", max_tokens=4096, system="Answer briefly.",
            messages=[{"role": "user", "content": "Hi"}],
        )
        self.assertEqual(result, "ok")
        self.assertIsNone(result.stop_reason)
        self.assertIsNone(result.output_tokens)
        self.assertFalse(result.truncated)

        self.create.return_value.stop_reason = "end_turn"
        result = backend.complete("Answer briefly.", [{"role": "user", "content": "Bye"}])
        self.assertEqual(self.create.call_count, 2)
        self.sdk.Anthropic.assert_called_once_with(api_key="fake-key")
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertFalse(result.truncated)

    def test_missing_or_invalid_key_configuration_prevents_client_creation(self) -> None:
        for names in ("OFFLINE_KEY", " , "):
            with self.subTest(names=names):
                os.environ["CONSTRAIN_ANTHROPIC_API_KEY_ENV"] = names
                with self.assertRaises(BackendAuthError) as caught:
                    AnthropicBackend()
                self.assertIsInstance(caught.exception.__cause__, KeyConfigError)
                self.assertEqual(str(caught.exception), str(caught.exception.__cause__))
                self.sdk.Anthropic.assert_not_called()

    def test_ordered_text_and_termination_evidence(self) -> None:
        self.create.return_value = SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="First "),
                SimpleNamespace(type="tool_use", text="ignore"),
                SimpleNamespace(type="text", text=42),
                SimpleNamespace(type="text", text="and "),
                SimpleNamespace(type="text", text="last."),
            ],
            stop_reason="max_tokens",
            usage=SimpleNamespace(output_tokens=73),
        )
        result = AnthropicBackend(client=self.client).complete("Summarize.", [])
        self.assertIsInstance(result, Completion)
        self.assertEqual(result, "First and last.")
        self.assertEqual(result.stop_reason, "max_tokens")
        self.assertEqual(result.output_tokens, 73)
        self.assertTrue(result.truncated)

    def test_no_usable_text(self) -> None:
        backend = AnthropicBackend(client=self.client)
        for content in (
            [],
            [SimpleNamespace(type="tool_use", text="ignore")],
            [SimpleNamespace(type="text", text=42)],
            [SimpleNamespace(type="text", text="")],
        ):
            with self.subTest(content=content):
                self.create.return_value = SimpleNamespace(content=content)
                with self.assertRaisesRegex(RuntimeError, "^API returned no text content$"):
                    backend.complete("Answer.", [])

    def test_provider_errors_preserve_message_and_cause(self) -> None:
        backend = AnthropicBackend(client=self.client)
        for provider, expected in (
            (self.sdk.RateLimitError, BackendRateLimitError),
            (self.sdk.APITimeoutError, BackendTimeoutError),
            (self.sdk.APIConnectionError, BackendConnectionError),
            (self.sdk.AuthenticationError, BackendAuthError),
        ):
            with self.subTest(provider=provider):
                failure = provider("simulated failure")
                self.create.side_effect = failure
                with self.assertRaises(expected) as caught:
                    backend.complete("Answer.", [])
                self.assertEqual(str(caught.exception), "simulated failure")
                self.assertIs(caught.exception.__cause__, failure)
