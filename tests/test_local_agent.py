"""Local command settings, prompt delivery, and response handling."""

import os
import subprocess
from unittest import TestCase
from unittest.mock import patch

from constrain.backends import BackendConnectionError
from constrain.backends.local_agent import LocalAgentBackend


class TestLocalAgent(TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.which = self.enterContext(
            patch("constrain.backends.local_agent.shutil.which", return_value="/bin/agent")
        )
        self.run_agent = self.enterContext(patch("constrain.backends.local_agent.subprocess.run"))
        self.run_agent.return_value = subprocess.CompletedProcess([], 0, "done", "")

    def _backend(self, model: str | None = None) -> LocalAgentBackend:
        return LocalAgentBackend(
            name="sample",
            command="agent",
            args_template=["ask", "{model}", "{prompt}"],
            model=model,
            cwd="/work/notes",
            max_tokens=512,
        )

    def test_explicit_model_wins_in_quoted_arguments(self) -> None:
        os.environ["CONSTRAIN_SAMPLE_MODEL"] = "from-env"
        os.environ["CONSTRAIN_SAMPLE_ARGS"] = "--label 'short answer' --model {model} {prompt}"

        self._backend(model="chosen").complete("Answer briefly.", [])

        command = self.run_agent.call_args.args[0]
        self.assertEqual(command[:-1], ["agent", "--label", "short answer", "--model", "chosen"])

    def test_missing_default_executable(self) -> None:
        self.which.return_value = None
        with self.assertRaises(BackendConnectionError):
            self._backend()

    def test_prompt_in_project_directory_without_model(self) -> None:
        messages = [
            {"role": "user", "content": "Summarize the notes."},
            {"role": "assistant", "content": "Which section?"},
            {"role": "user", "content": "Only the conclusion."},
        ]
        self._backend().complete("Use bullet points.", messages, max_tokens=73)

        call = self.run_agent.call_args
        self.assertEqual(call.kwargs["cwd"], "/work/notes")
        command = call.args[0]
        self.assertEqual(command[:-1], ["agent", "ask"])
        prompt = command[-1]
        self.assertIn("Use bullet points.", prompt)
        self.assertIn("maximum output tokens: 73", prompt)
        self.assertIn(
            "user: Summarize the notes.\nassistant: Which section?\nuser: Only the conclusion.",
            prompt,
        )

    def test_launch_failure_after_executable_lookup(self) -> None:
        self.run_agent.side_effect = FileNotFoundError("working directory missing")
        with self.assertRaisesRegex(BackendConnectionError, "working directory missing"):
            self._backend().complete("Summarize.", [])

    def test_exit_one_reports_stdout_when_stderr_is_blank(self) -> None:
        self.run_agent.return_value = subprocess.CompletedProcess([], 1, "invalid option\n", " \t")
        with self.assertRaisesRegex(BackendConnectionError, "exited 1: invalid option"):
            self._backend().complete("Summarize.", [])

    def test_stderr_cannot_replace_blank_success_output(self) -> None:
        self.run_agent.return_value = subprocess.CompletedProcess([], 0, " \r\n", "warning")
        with self.assertRaisesRegex(RuntimeError, "empty response"):
            self._backend().complete("Summarize.", [])
