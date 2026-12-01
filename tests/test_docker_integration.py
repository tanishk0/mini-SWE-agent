"""Opt in with RUN_DOCKER_TESTS=1. Uses local Docker, never a paid LLM API."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent import Agent
from docker_environment import DockerEnvironment
from model import Model
from tests.test_agent import bad_request, tool_response


@unittest.skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1", "requires local Docker sandbox image")
class DockerIntegrationTests(unittest.TestCase):
    def test_mounted_edits_persist_and_export_preserves_user_index(self):
        for committed in (True, False):
            with self.subTest(committed=committed), tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                repo = Path(directory).resolve()
                def git(*args):
                    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                                          capture_output=True, timeout=15).stdout
                git("init")
                (repo / "existing.txt").write_text("original\n", encoding="utf-8")
                git("add", "existing.txt")
                if committed:
                    git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
                        "commit", "-m", "initial")
                (repo / "existing.txt").write_text("local edit\n", encoding="utf-8")
                index_before = (repo / ".git" / "index").read_bytes()
                env = DockerEnvironment(workspace=repo)
                try:
                    result = env.execute("printf 'real code\\n' > generated.py")
                    self.assertEqual(result["returncode"], 0, result["error"])
                    self.assertEqual((repo / "generated.py").read_text(), "real code\n")
                    patch_text = env.get_changes()
                    self.assertIn("generated.py", patch_text)
                    self.assertIn("+local edit", patch_text)
                    self.assertEqual((repo / ".git" / "index").read_bytes(), index_before)
                finally:
                    env.cleanup()
                self.assertTrue((repo / "generated.py").exists())

    @patch("model.os.getenv", side_effect=lambda name, default=None:
           "test-key" if name == "NVIDIA_NIM_API_KEY" else default)
    def test_loop_timeout_patch_recovery_and_cleanup(self, getenv):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "source"
            repo.mkdir()
            (repo / "README").write_text("test repository\n", encoding="utf-8")
            def git(*args):
                result = subprocess.run(["git", "-C", str(repo), *args],
                                        capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
            git("init")
            git("add", "README")
            git("-c", "user.name=agent test", "-c", "user.email=test@example.invalid",
                "commit", "-m", "initial")

            env = DockerEnvironment()
            try:
                env.provision_repo(str(repo))
                contents = "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n"
                messages = iter([
                    tool_response("bash", "{"),
                    tool_response("bash", {"command": "sleep 20; touch should_not_exist"}),
                    tool_response("write_file", {"path": "calculator.py", "content": contents}),
                    tool_response("bash", {"command": "python -c 'from calculator import add, subtract; assert add(2, 3) == 5; assert subtract(5, 2) == 3'"}),
                    {"role": "assistant", "content": "done"},
                ])
                histories = []
                calls = 0
                def completion(**kwargs):
                    nonlocal calls
                    calls += 1
                    # Exercise the real Model/Tenacity retry path too.
                    if calls == 1:
                        raise bad_request()
                    histories.append(list(kwargs["messages"]))
                    response = Mock()
                    response.choices = [Mock()]
                    response.choices[0].message.model_dump.return_value = next(messages)
                    return response
                agent = Agent(Model("nvidia_nim/test"), env, command_timeout=2, max_runtime=30)
                with patch("model.litellm.completion", side_effect=completion), \
                     patch("builtins.input", return_value="y"), \
                     patch("tenacity.nap.time.sleep"):
                    result = agent.run("create calculator and verify it")
                self.assertEqual(result["content"], "done")
                self.assertTrue(any("timed out" in m.get("content", "")
                                    for history in histories for m in history if m["role"] == "tool"))
                self.assertEqual(env.execute("test ! -e should_not_exist")["returncode"], 0)
                patch_text = env.get_changes()
                self.assertIn("calculator.py", patch_text)
                self.assertIn("+def add(a, b):", patch_text)
                recovery = Path(directory) / "recovered"
                env.save_workspace(recovery)
                self.assertEqual((recovery / "calculator.py").read_text(encoding="utf-8"), contents)
                # Simulate reaching a limit after partial edits; the patch remains available.
                agent = Agent(Mock(), env, max_iterations=1)
                agent.model.query.return_value = tool_response("bash", {"command": "true"})
                with patch("builtins.input", return_value="y"), self.assertRaises(RuntimeError):
                    agent.run("continue")
                self.assertIn("calculator.py", env.get_changes())
            finally:
                env.cleanup()
            check = subprocess.run(["docker", "inspect", env.container_name],
                                   capture_output=True, text=True, timeout=10)
            self.assertNotEqual(check.returncode, 0, "container should be removed")


if __name__ == "__main__":
    unittest.main()
