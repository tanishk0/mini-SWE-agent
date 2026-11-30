import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import litellm

from agent import Agent
from model import Model


def bad_request(message="tool_use_failed"):
    return litellm.BadRequestError(message=message, model="test", llm_provider="groq")


class ModelTests(unittest.TestCase):
    @patch("model.litellm.completion")
    def test_retry_adds_feedback_without_mutating_history(self, completion):
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.model_dump.return_value = {"content": "done"}
        completion.side_effect = [bad_request(), response]
        messages = [{"role": "user", "content": "Create a calculator"}]
        self.assertEqual(Model("test").query(messages), {"content": "done"})
        self.assertEqual(len(messages), 1)
        self.assertIn("valid JSON", completion.call_args.kwargs["messages"][-1]["content"])

    @patch("model.litellm.completion")
    def test_retries_are_bounded(self, completion):
        completion.side_effect = bad_request()
        with self.assertRaisesRegex(RuntimeError, "all 3 attempts"):
            Model("test").query([])
        self.assertEqual(completion.call_count, 3)

    @patch("model.litellm.completion")
    def test_unrelated_bad_request_is_not_retried(self, completion):
        completion.side_effect = bad_request("invalid model")
        with self.assertRaises(litellm.BadRequestError):
            Model("test").query([])
        self.assertEqual(completion.call_count, 1)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.env = Mock()
        self.agent = Agent(Mock(), self.env)

    def action(self, name, arguments):
        return self.agent.parse_tool_calls({"tool_calls": [{
            "id": "call_1", "function": {"name": name, "arguments": arguments}
        }]})[0]

    def test_invalid_calls_become_tool_feedback(self):
        for name, args in [("bash", "{"), ("bash", "[]"),
                           ("bash", '{"command": 1}'), ("unknown", "{}")]:
            with self.subTest(name=name, args=args), patch("builtins.input") as approval:
                results = self.agent.execute_actions([self.action(name, args)])
                self.agent.add_tool_results(results)
                self.assertIn("Invalid tool call", self.agent.messages[-1]["content"])
                approval.assert_not_called()
        self.env.execute.assert_not_called()

    def test_rejected_write_does_not_execute(self):
        action = self.action("write_file", json.dumps({"path": "x.py", "content": "x = 1"}))
        with patch("builtins.input", return_value="n"):
            self.agent.execute_actions([action])
        self.env.execute.assert_not_called()

    def test_write_preserves_content_and_rejects_escape(self):
        content = 'Quotes: " and \'\nUnicode: –\n$(echo unsafe) `echo unsafe`\n'
        with tempfile.TemporaryDirectory() as directory:
            for path, should_succeed in [("nested/file.txt", True), ("../escape.txt", False)]:
                action = self.action("write_file", json.dumps({"path": path, "content": content}))
                # Run the generated Python program without requiring Docker or a Linux shell.
                argv = shlex.split(action["command"])
                result = subprocess.run([sys.executable, *argv[1:]], cwd=directory,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, should_succeed, result.stderr)
            self.assertEqual((Path(directory) / "nested/file.txt").read_text(encoding="utf-8"), content)

    def test_approved_bash_executes(self):
        self.env.execute.return_value = {"output": "ok", "error": "", "returncode": 0}
        action = self.action("bash", '{"command": "ls"}')
        with patch("builtins.input", return_value="y"):
            self.agent.execute_actions([action])
        self.env.execute.assert_called_once_with("ls")


if __name__ == "__main__":
    unittest.main()
