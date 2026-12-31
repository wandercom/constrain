"""Local agents receive the full request and surface launch, exit, and output failures."""

import os
import subprocess
from unittest import TestCase
from unittest.mock import patch

from constrain.backends import BackendConnectionError
from constrain.backends.local_agent import LocalAgentBackend


class TestLocalAgentContract(TestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ, {"CONSTRAIN_SAMPLE_COMMAND": "sample-cli"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        lookup = patch("constrain.backends.local_agent.shutil.which", return_value="/bin/sample-cli")
        self.which = lookup.start()
        self.addCleanup(lookup.stop)
        execution = patch("constrain.backends.local_agent.subprocess.run")
        self.run_agent = execution.start()
        self.addCleanup(execution.stop)

    def _backend(self) -> LocalAgentBackend:
        return LocalAgentBackend(
            name="sample",
            command="fallback",
            args_template=["{prompt}"],
            cwd="/work/sample project",
            max_tokens=800,
        )

    def test_missing_command_identifies_executable_and_override(self) -> None:
        self.which.return_value = None
        with self.assertRaises(BackendConnectionError) as caught:
            self._backend()
        self.which.assert_called_once_with("sample-cli")
        self.assertIn("sample-cli", str(caught.exception))
        self.assertIn("CONSTRAIN_SAMPLE_COMMAND", str(caught.exception))
        self.run_agent.assert_not_called()

    def test_command_preserves_quoted_args_and_full_conversation(self) -> None:
        os.environ["CONSTRAIN_SAMPLE_ARGS"] = (
            'ask --label "two words" {model} --limit {max_tokens} --system {system} {prompt}'
        )
        self.run_agent.return_value = subprocess.CompletedProcess([], 0, "  blue\n", "")
        messages = [
            {"role": "user", "content": "Choose a color."},
            {"role": "assistant", "content": "Any preference?"},
            {"role": "user", "content": "A cool tone."},
        ]
        answer = self._backend().complete("Use one word.", messages, max_tokens=37)

        self.assertEqual(answer, "blue")
        prompt = (
            "System instructions:\nUse one word.\n\n"
            "Return only the requested content. Target maximum output tokens: 37.\n\n"
            "Conversation:\nuser: Choose a color.\nassistant: Any preference?\n"
            "user: A cool tone."
        )
        self.run_agent.assert_called_once_with(
            ["sample-cli", "ask", "--label", "two words", "--limit", "37",
             "--system", "Use one word.", prompt],
            cwd="/work/sample project",
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_launch_error_preserves_cause(self) -> None:
        error = OSError("launch failed")
        self.run_agent.side_effect = error
        with self.assertRaisesRegex(BackendConnectionError, "launch failed") as caught:
            self._backend().complete("Answer briefly.", [])
        self.assertIs(caught.exception.__cause__, error)

    def test_exit_one_prefers_stderr_over_partial_output(self) -> None:
        self.run_agent.return_value = subprocess.CompletedProcess([], 1, "partial", " busy\n")
        with self.assertRaisesRegex(BackendConnectionError, "^sample exited 1: busy$"):
            self._backend().complete("Answer briefly.", [])

    def test_failed_exit_uses_stdout_when_stderr_is_blank(self) -> None:
        self.run_agent.return_value = subprocess.CompletedProcess([], 7, " bad input\n", " \n")
        with self.assertRaisesRegex(BackendConnectionError, "^sample exited 7: bad input$"):
            self._backend().complete("Answer briefly.", [])

    def test_success_requires_nonblank_output(self) -> None:
        for output in ("", " \t\n"):
            with self.subTest(output=output):
                self.run_agent.return_value = subprocess.CompletedProcess([], 0, output, "")
                with self.assertRaisesRegex(RuntimeError, "sample returned an empty response"):
                    self._backend().complete("Answer briefly.", [])
