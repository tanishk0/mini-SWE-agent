import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docker_environment import DockerEnvironment
from main import parse_args, prepare_workspace


class CliTests(unittest.TestCase):
    @patch("builtins.input", side_effect=["", "Add a command line interface"])
    def test_interactive_repo_and_task(self, prompt):
        args = parse_args([])
        self.assertEqual(args.repo, ".")
        self.assertEqual(args.task, "Add a command line interface")

    @patch("builtins.input")
    def test_explicit_args_need_no_prompts(self, prompt):
        args = parse_args(["--repo", "somewhere", "--task", "Fix the bug"])
        self.assertEqual(args.repo, "somewhere")
        self.assertEqual(args.task, "Fix the bug")
        prompt.assert_not_called()

    @patch("builtins.input", side_effect=[".", "  "])
    def test_empty_task_is_rejected(self, prompt):
        with self.assertRaises(SystemExit):
            parse_args([])

    def test_local_repo_preserves_uncommitted_files(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            (repo / "pending.txt").write_text("uncommitted", encoding="utf-8")
            self.assertEqual(prepare_workspace(str(repo)), repo)
            self.assertEqual((repo / "pending.txt").read_text(), "uncommitted")

    def test_invalid_path_does_not_fall_back_to_demo(self):
        with self.assertRaisesRegex(ValueError, "existing local project folder"):
            prepare_workspace("nonexistent-folder-12345")

    def test_plain_folder_is_initialized_without_changing_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory).resolve()
            (repo / "index.html").write_text("<h1>Existing page</h1>", encoding="utf-8")
            self.assertEqual(prepare_workspace(str(repo)), repo)
            self.assertTrue((repo / ".git").is_dir())
            self.assertEqual((repo / "index.html").read_text(), "<h1>Existing page</h1>")
            result = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("?? index.html", result.stdout)

    @patch("main.subprocess.run")
    def test_git_permission_error_does_not_initialize(self, run):
        run.return_value = subprocess.CompletedProcess([], 128, stdout="", stderr="Permission denied")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Permission denied"):
                prepare_workspace(directory)
        self.assertEqual(run.call_count, 1)

    @patch("main.subprocess.run")
    def test_initialization_failure_reports_git_error(self, run):
        run.side_effect = [
            subprocess.CompletedProcess([], 128, stdout="", stderr="fatal: not a git repository"),
            subprocess.CompletedProcess([], 128, stdout="", stderr="Cannot create .git: Permission denied"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Cannot initialize.*Permission denied"):
                prepare_workspace(directory)

    @patch("main.subprocess.run")
    def test_remote_clone_uses_persistent_destination(self, run):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "checkout"
            self.assertEqual(prepare_workspace("https://github.com/example/project.git", destination),
                             destination.resolve())
            self.assertEqual(run.call_args.args[0], ["git", "clone", "--",
                             "https://github.com/example/project.git", str(destination.resolve())])

    def test_remote_clone_does_not_overwrite_existing_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare_workspace("https://github.com/example/project.git", Path(directory))

    @patch("docker_environment.subprocess.run")
    def test_container_mounts_selected_working_copy(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="container-id\n", stderr="")
        with tempfile.TemporaryDirectory(prefix="repo with spaces ") as directory:
            DockerEnvironment(workspace=directory)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--mount") + 1],
                             f"type=bind,source={Path(directory).resolve()},target=/workspace/repo")
