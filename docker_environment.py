import logging
import subprocess
import tempfile
import uuid
from pathlib import Path

from environment import run_command

logger = logging.getLogger(__name__)


class DockerEnvironment:
    def __init__(self, workspace=None):
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.container_name = f"agent-{uuid.uuid4().hex[:8]}"
        self.container_id = self.container_name
        try:
            self.start_container()
        except BaseException:
            self.cleanup()
            raise

    def start_container(self):
        mount = []
        if self.workspace is not None:
            mount = ["--mount", f"type=bind,source={self.workspace},target=/workspace/repo"]
        result = subprocess.run(
            [
                "docker", "run", "-d", "--rm",
                "--name", self.container_name,
                "--memory", "512m",
                "--cpus", "1",
                "--pids-limit", "128",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--network", "none",
                *mount,
                "coding-agent-sandbox", "sleep", "infinity"
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30
        )

        self.container_id = result.stdout.strip()
        logger.info("Started container %s", self.container_name)

    def execute(self, command: str, timeout=30):
        # GNU timeout also kills the command inside Docker, not just the local CLI.
        # Reserve time for the CLI to return before its own timeout expires.
        inner_timeout = max(0.01, timeout - min(2, timeout / 2))
        result = run_command(
            [
                "docker", "exec",
                "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "GIT_CONFIG_COUNT=1",
                "-e", "GIT_CONFIG_KEY_0=safe.directory",
                "-e", "GIT_CONFIG_VALUE_0=/workspace/repo",
                "-w", "/workspace/repo",
                self.container_id,
                "timeout", "--signal=KILL", f"{inner_timeout}s",
                "bash", "-c", command
            ],
            timeout=timeout
        )
        if result["returncode"] in (124, 137):
            result["error"] += "\nCommand timed out or was killed (possibly by the memory limit). Use a shorter command."
            logger.warning("Container command timed out or was killed: code=%s", result["returncode"])
        return result

    def cleanup(self):
        # rm -f also covers containers whose startup was interrupted.
        result = run_command(["docker", "rm", "-f", self.container_name], timeout=15)
        if result["returncode"] != 0:
            logger.error("Container cleanup failed for %s: %s", self.container_name, result["error"])
        else:
            logger.info("Removed container %s", self.container_name)

    def provision_repo(self, repo_url: str):
        logger.info("Provisioning repository into %s", self.container_name)
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_path = Path(temp_dir) / "repo"

            subprocess.run(
                ["git", "clone", "--depth", "1", "--", repo_url, str(repo_path)],
                check=True,
                timeout=60
            )

            subprocess.run(
                [
                    "docker", "cp",
                    str(repo_path),
                    f"{self.container_id}:/workspace/repo"
                ],
                check=True,
                timeout=30
            )

    def get_changes(self):
        # Export is deliberately not truncated: it is a recovery artifact, not LLM context.
        # Use a temporary index so exporting never stages files in the user's repo.
        result = self.execute(
            'export GIT_INDEX_FILE=$(mktemp); rm -f "$GIT_INDEX_FILE"; '
            'trap \'rm -f "$GIT_INDEX_FILE"\' EXIT; '
            'if git rev-parse --verify HEAD >/dev/null 2>&1; then '
            'git read-tree HEAD || exit; fi; '
            'git -c core.autocrlf=false add -A && '
            'git diff --cached --binary --no-ext-diff --no-textconv'
        )
        if result["returncode"] != 0:
            raise RuntimeError(result["error"])
        return result["output"]

    def save_workspace(self, destination):
        """Fallback when a patch cannot be generated (for example, broken git metadata)."""
        result = run_command([
            "docker", "cp", f"{self.container_id}:/workspace/repo", str(destination)
        ], timeout=30)
        if result["returncode"] != 0:
            raise RuntimeError(result["error"])
