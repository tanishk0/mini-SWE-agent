"""Unit tests for the agent, model, environments, and cleanup lifecycle."""
import json
import argparse
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import litellm

from agent import Agent
from model import Model
from environment import Environment, run_command, truncate_output
from docker_environment import DockerEnvironment
import main as entrypoint


def bad_request(message="tool_use_failed"):
    return litellm.BadRequestError(message=message, model="test", llm_provider="nvidia_nim")


class ModelTests(unittest.TestCase):
    def setUp(self):
        patch("model.os.getenv", side_effect=lambda name, default=None:
              "test-key" if name == "NVIDIA_NIM_API_KEY" else default).start()
        self.sleep = patch("tenacity.nap.time.sleep").start()
        self.addCleanup(patch.stopall)

    @patch("model.litellm.completion")
    def test_retry_adds_feedback_without_mutating_history(self, completion):
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.model_dump.return_value = {"content": "done"}
        completion.side_effect = [bad_request(), response]
        messages = [{"role": "user", "content": "Create a calculator"}]
        self.assertEqual(Model("nvidia_nim/test").query(messages), {"content": "done"})
        self.assertEqual(len(messages), 1)
        self.assertIn("valid JSON", completion.call_args.kwargs["messages"][-1]["content"])

    @patch("model.litellm.completion")
    def test_retries_are_bounded(self, completion):
        completion.side_effect = bad_request()
        with self.assertRaises(litellm.BadRequestError):
            Model("nvidia_nim/test").query([])
        self.assertEqual(completion.call_count, 3)

    @patch("model.litellm.completion")
    def test_unrelated_bad_request_is_not_retried(self, completion):
        completion.side_effect = bad_request("invalid model")
        with self.assertRaises(litellm.BadRequestError):
            Model("nvidia_nim/test").query([])
        self.assertEqual(completion.call_count, 1)

    @patch("model.litellm.completion")
    def test_transient_failures_use_exponential_backoff(self, completion):
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.model_dump.return_value = {"content": "done"}
        completion.side_effect = [
            litellm.RateLimitError(message="busy", model="test", llm_provider="nvidia_nim"),
            litellm.APIConnectionError(message="offline", model="test", llm_provider="nvidia_nim"),
            response,
        ]
        self.assertEqual(Model("nvidia_nim/test").query([]), {"content": "done"})
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2])
        self.assertEqual(completion.call_args.kwargs["num_retries"], 0)

    @patch("model.litellm.completion")
    def test_mixed_errors_share_one_attempt_budget(self, completion):
        completion.side_effect = [bad_request(),
            litellm.RateLimitError(message="busy", model="test", llm_provider="nvidia_nim")]
        with self.assertRaises(litellm.RateLimitError):
            Model("nvidia_nim/test", max_api_attempts=2).query([])
        self.assertEqual(completion.call_count, 2)

    @patch("model.litellm.completion")
    def test_deadline_prevents_retry_sleep(self, completion):
        completion.side_effect = bad_request()
        with self.assertRaises(TimeoutError):
            Model("nvidia_nim/test").query([], deadline=time.monotonic() + 0.5)
        self.sleep.assert_not_called()
        self.assertLessEqual(completion.call_args.kwargs["timeout"], 0.5)

    @patch("model.litellm.completion")
    def test_expired_deadline_makes_no_call(self, completion):
        with self.assertRaises(TimeoutError):
            Model("nvidia_nim/test").query([], deadline=time.monotonic() - 1)
        completion.assert_not_called()

    @patch("model.litellm.completion")
    def test_timeout_and_server_failures_are_retryable(self, completion):
        errors = [
            litellm.Timeout(message="timeout", model="test", llm_provider="nvidia_nim"),
            litellm.InternalServerError(message="server", model="test", llm_provider="nvidia_nim"),
            litellm.ServiceUnavailableError(message="unavailable", model="test", llm_provider="nvidia_nim"),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                completion.reset_mock()
                completion.side_effect = error
                with self.assertRaises(type(error)):
                    Model("nvidia_nim/test", max_api_attempts=2).query([])
                self.assertEqual(completion.call_count, 2)

    @patch("model.litellm.completion")
    def test_calls_retries_and_errors_are_logged(self, completion):
        completion.side_effect = bad_request()
        with self.assertLogs("model", level="INFO") as logs, self.assertRaises(litellm.BadRequestError):
            Model("nvidia_nim/test", max_api_attempts=2).query([])
        self.assertIn("LLM call model=nvidia_nim/test", "\n".join(logs.output))
        self.assertIn("Retrying LLM call", "\n".join(logs.output))
        self.assertIn("LLM call failed", "\n".join(logs.output))


class ModelConfigTests(unittest.TestCase):
    @patch("model.litellm.completion")
    def test_nvidia_endpoint_key_and_tools_are_passed(self, completion):
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.model_dump.return_value = {"content": "done"}
        completion.return_value = response
        for name in ("nvidia_nim/openai/gpt-oss-120b", "nvidia_nim/z-ai/glm4.7"):
            settings = {"MODEL_NAME": name, "NVIDIA_NIM_API_KEY": "nvidia-test-key",
                        "GROQ_API_KEY": "unused-key"}
            with self.subTest(model=name), patch("model.os.getenv", side_effect=settings.get):
                self.assertEqual(Model().query([]), {"content": "done"})
                kwargs = completion.call_args.kwargs
                self.assertEqual(kwargs["model"], name)
                self.assertEqual(kwargs["api_key"], "nvidia-test-key")
                self.assertEqual(kwargs["api_base"], "https://integrate.api.nvidia.com/v1")
                self.assertEqual({tool["function"]["name"] for tool in kwargs["tools"]},
                                 {"bash", "write_file"})
            _, provider, _, _ = litellm.get_llm_provider(model=name, api_key="test-key")
            self.assertEqual(provider, "nvidia_nim")

    def test_default_uses_nvidia(self):
        settings = {"NVIDIA_NIM_API_KEY": "test-key"}
        with patch("model.os.getenv", side_effect=lambda name, default=None: settings.get(name, default)):
            self.assertEqual(Model().model_name, "nvidia_nim/openai/gpt-oss-120b")

    def test_explicit_model_overrides_environment(self):
        settings = {"MODEL_NAME": "nvidia_nim/test", "NVIDIA_NIM_API_KEY": "test-key"}
        with patch("model.os.getenv", side_effect=settings.get):
            self.assertEqual(Model("nvidia_nim/z-ai/glm4.7").model_name, "nvidia_nim/z-ai/glm4.7")

    def test_missing_or_blank_nvidia_key_does_not_use_other_provider_keys(self):
        for key in ("", "   "):
            settings = {"MODEL_NAME": "nvidia_nim/openai/gpt-oss-120b",
                        "GROQ_API_KEY": "other-key", "NVIDIA_NIM_API_KEY": key}
            with self.subTest(key=key), patch("model.os.getenv", side_effect=settings.get):
                with self.assertRaisesRegex(ValueError, "Set NVIDIA_NIM_API_KEY"):
                    Model()

    def test_unsupported_or_empty_models_are_rejected(self):
        for name in ("", "openai/other", "groq/test", "deepseek/deepseek-chat",
                     "zai/glm-4.7", "nvidia_nim/", "nvidia_nim/   ", "gpt-oss-120b"):
            with self.subTest(model=name), self.assertRaisesRegex(ValueError, "MODEL_NAME"):
                Model(name)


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
        self.env.execute.assert_called_once_with("ls", timeout=30)

    def test_required_types_extra_fields_and_nul_are_rejected(self):
        for name, args in [
            ("bash", {}), ("bash", {"command": True}),
            ("bash", {"command": "ls", "extra": 1}), ("bash", {"command": "\x00"}),
            ("write_file", {"path": "x"}),
            ("write_file", {"path": "x", "content": 1}),
            ("write_file", {"path": "", "content": ""}),
        ]:
            with self.subTest(name=name, args=args):
                self.assertIn("error", self.action(name, json.dumps(args)))

    def test_output_is_bounded_before_entering_history(self):
        self.agent.max_output_chars = 100
        result = {"output": "a" * 10000 + "tail", "error": "b" * 10000, "returncode": 1}
        self.agent.add_tool_results([{"tool_call_id": "call_1", "result": result}])
        saved = json.loads(self.agent.messages[-1]["content"])
        self.assertEqual(len(saved["output"]), 100)
        self.assertEqual(len(saved["error"]), 100)
        self.assertTrue(saved["output"].endswith("tail"))
        self.assertIn("truncated", saved["output"])
        self.assertEqual(len(result["output"]), 10004)

    def test_iteration_limit(self):
        self.agent.max_iterations = 2
        self.agent.model.query.return_value = tool_response("bash", {"command": "ls"})
        with patch("builtins.input", return_value="n"), self.assertRaisesRegex(RuntimeError, "iteration"):
            self.agent.run("task")
        self.assertEqual(self.agent.model.query.call_count, 2)

    def test_invalid_tool_recovery_is_bounded(self):
        self.agent.max_tool_errors = 2
        self.agent.model.query.return_value = tool_response("bash", "{")
        with self.assertRaisesRegex(RuntimeError, "invalid tool-call"):
            self.agent.run("task")
        self.assertEqual(self.agent.model.query.call_count, 2)
        self.env.execute.assert_not_called()

    def test_runtime_expiring_during_approval_prevents_execution(self):
        def approval(_):
            self.agent.deadline = time.monotonic() - 1
            return "y"
        with patch("builtins.input", side_effect=approval), self.assertRaises(TimeoutError):
            self.agent.execute_actions([self.action("bash", '{"command": "ls"}')])
        self.env.execute.assert_not_called()

    def test_expired_runtime_prevents_another_model_call(self):
        self.agent.deadline = time.monotonic() - 1
        with self.assertRaises(TimeoutError):
            self.agent.query()
        self.agent.model.query.assert_not_called()

    def test_missing_tool_id_stops_without_execution(self):
        with self.assertRaisesRegex(RuntimeError, "valid ID"):
            self.agent.parse_tool_calls({"tool_calls": [{"function": {"name": "bash"}}]})
        self.env.execute.assert_not_called()

    def test_complete_loop_recovers_then_finishes(self):
        snapshots = []
        responses = iter([tool_response("bash", "{"),
                          tool_response("bash", {"command": "sleep 100"}),
                          tool_response("write_file", {"path": "x.py", "content": "x = 1"}),
                          {"role": "assistant", "content": "done"}])
        def query(messages, deadline):
            snapshots.append(list(messages))
            return next(responses)
        self.agent.model.query.side_effect = query
        self.env.execute.side_effect = [
            {"output": "partial", "error": "Command timed out", "returncode": 124},
            {"output": "", "error": "", "returncode": 0},
        ]
        with patch("builtins.input", return_value="y"):
            result = self.agent.run("write x.py")
        self.assertEqual(result["content"], "done")
        self.assertIn("Invalid tool call", snapshots[1][-1]["content"])
        self.assertIn("timed out", snapshots[2][-1]["content"])
        self.assertEqual(self.env.execute.call_count, 2)
        self.assertIsNotNone(self.agent.deadline)


def tool_response(name, args):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
    }]}


class EnvironmentTests(unittest.TestCase):
    @patch("environment.subprocess.run")
    def test_timeout_returns_partial_output(self, run):
        run.side_effect = subprocess.TimeoutExpired("cmd", 1, output=b"partial", stderr=b"warning")
        result = Environment().execute("sleep 10", timeout=1)
        self.assertEqual(result["returncode"], 124)
        self.assertEqual(result["output"], "partial")
        self.assertIn("warning", result["error"])
        self.assertIn("timed out", result["error"])

    def test_real_subprocess_timeout(self):
        result = run_command([sys.executable, "-u", "-c",
                              "import time; print('started'); time.sleep(10)"], timeout=0.5)
        self.assertEqual(result["returncode"], 124)
        self.assertIn("started", result["output"])

    @patch("environment.subprocess.run", side_effect=FileNotFoundError("missing"))
    def test_missing_executable_is_tool_error(self, run):
        self.assertIn("Could not start", Environment().execute("ls")["error"])

    def test_truncation_small_limits(self):
        for limit in (1, 26, 27, 100):
            self.assertEqual(len(truncate_output("x" * 1000, limit)), limit)

    @patch("environment.subprocess.run")
    def test_command_and_result_are_logged(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, stdout="partial", stderr="failure")
        with self.assertLogs("environment", level="INFO") as logs:
            result = Environment().execute("false")
        self.assertEqual(result["returncode"], 1)
        self.assertIn("Executing:", logs.output[0])
        self.assertIn("code=1 stdout=partial stderr=failure", logs.output[1])

    @patch("docker_environment.subprocess.run")
    def test_startup_keeps_sandbox_restrictions(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="container-id\n", stderr="")
        env = DockerEnvironment()
        args = run.call_args.args[0]
        for flag in ("--memory", "--cpus", "--pids-limit", "--cap-drop", "--security-opt", "--network", "none"):
            self.assertIn(flag, args)
        self.assertEqual(env.container_id, "container-id")

    @patch("docker_environment.run_command")
    @patch("docker_environment.subprocess.run", side_effect=subprocess.TimeoutExpired("docker run", 30))
    def test_startup_failure_attempts_cleanup(self, run, command):
        command.return_value = {"returncode": 0, "output": "", "error": ""}
        with self.assertRaises(subprocess.TimeoutExpired):
            DockerEnvironment()
        self.assertEqual(command.call_args.args[0][:3], ["docker", "rm", "-f"])

    @patch("docker_environment.run_command")
    def test_docker_timeout_is_inside_container(self, command):
        env = DockerEnvironment.__new__(DockerEnvironment)
        env.container_id = "test-container"
        command.return_value = {"returncode": 137, "output": "", "error": ""}
        result = env.execute("sleep 100", timeout=5)
        self.assertIn("timeout", command.call_args.args[0])
        self.assertIn("--signal=KILL", command.call_args.args[0])
        self.assertEqual(command.call_args.kwargs["timeout"], 5)
        self.assertIn("timed out", result["error"])

    def test_patch_export_is_not_truncated(self):
        env = DockerEnvironment.__new__(DockerEnvironment)
        env.execute = Mock(return_value={"returncode": 0, "output": "x" * 20000, "error": ""})
        self.assertEqual(len(env.get_changes()), 20000)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        patch("main.parse_args", return_value=argparse.Namespace(
            repo=".", workspace=None, task="Implement a feature", max_iterations=30,
            max_runtime=900)).start()
        patch("main.prepare_workspace", return_value=Path.cwd()).start()
        self.addCleanup(patch.stopall)

    @patch("main.prepare_workspace", side_effect=RuntimeError("clone failed"))
    @patch("main.Model")
    @patch("main.logging.basicConfig")
    @patch("main.logging.FileHandler")
    @patch("main.DockerEnvironment")
    def test_workspace_failure_does_not_start_container(self, docker, handler, config, model, prepare):
        with self.assertRaisesRegex(RuntimeError, "clone failed"):
            entrypoint.main()
        docker.assert_not_called()

    def test_recovery_and_cleanup_failures_preserve_original_error(self):
        env = Mock()
        env.get_changes.side_effect = RuntimeError("export failed")
        env.save_workspace.side_effect = RuntimeError("copy failed")
        env.cleanup.side_effect = RuntimeError("cleanup failed")
        agent = Mock()
        agent.run.side_effect = ValueError("original error")
        with patch("main.logging.basicConfig"), patch("main.logging.FileHandler"), \
             patch("main.DockerEnvironment", return_value=env), \
             patch("main.Model"), patch("main.Agent", return_value=agent), \
             patch("main.tempfile.mkdtemp", return_value="recovery-test"), \
             self.assertRaisesRegex(ValueError, "original error"):
            entrypoint.main()
        env.save_workspace.assert_called_once()
        env.cleanup.assert_called_once()

    def test_failure_preserves_patch_before_cleanup(self):
        self.check_lifecycle(failure=RuntimeError("original failure"))

    def test_keyboard_interrupt_preserves_patch_before_cleanup(self):
        self.check_lifecycle(failure=KeyboardInterrupt())

    def test_success_preserves_patch_before_cleanup(self):
        self.check_lifecycle()

    def test_failed_patch_uses_workspace_fallback(self):
        self.check_lifecycle(failure=RuntimeError("original failure"), patch_fails=True)

    def check_lifecycle(self, failure=None, patch_fails=False):
        env = Mock()
        events = []
        def export():
            events.append("export")
            if patch_fails:
                raise RuntimeError("git failed")
            return "complete patch"
        env.get_changes.side_effect = export
        env.save_workspace.side_effect = lambda path: events.append("copy")
        env.cleanup.side_effect = lambda: events.append("cleanup")
        agent = Mock()
        agent.run.return_value = {"content": "done"}
        if failure is not None:
            agent.run.side_effect = failure
        with patch("main.logging.basicConfig"), patch("main.logging.FileHandler"), \
             patch("main.DockerEnvironment", return_value=env), \
             patch("main.Model"), patch("main.Agent", return_value=agent), \
             patch("main.Path.write_text") as write, \
             patch("main.tempfile.mkdtemp", return_value="recovery-test"):
            if failure is not None:
                with self.assertRaises(type(failure)) as raised:
                    entrypoint.main()
                self.assertIs(raised.exception, failure)
            else:
                entrypoint.main()
                agent.run.assert_called_once_with("Implement a feature")
            if not patch_fails:
                write.assert_called_once_with("complete patch", encoding="utf-8")
        self.assertEqual(events, ["export", "copy", "cleanup"] if patch_fails else ["export", "cleanup"])


if __name__ == "__main__":
    unittest.main()
