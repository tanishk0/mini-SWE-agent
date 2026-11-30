import subprocess
import uuid
import tempfile
from pathlib import Path

class DockerEnvironment:
    def __init__(self):
        self.container_name = f"agent-{uuid.uuid4().hex[:8]}"
        self.start_container()

    def start_container(self):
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
                "coding-agent-sandbox", "sleep", "infinity"
            ],
            capture_output=True,
            text=True,
            check=True
        )

        self.container_id = result.stdout.strip()

    def execute(self, command: str):
        result = subprocess.run(
            [
                "docker", "exec",
                "-w", "/workspace/repo",
                self.container_id,
                "bash", "-c", command
            ],
            capture_output=True,
            text=True,
            timeout=30
        )

        return {
            "output": result.stdout,
            "error": result.stderr,
            "returncode": result.returncode
        }

    def cleanup(self):
        subprocess.run(
            ["docker", "stop", self.container_id],
            capture_output=True,
            text=True,
            check=True
        )

    def provision_repo(self, repo_url: str):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_path = Path(temp_dir) / "repo"

            subprocess.run(
                ["git", "clone", "--depth", "1", "--", repo_url, str(repo_path)],
                check=True
            )

            subprocess.run(
                [
                    "docker", "cp",
                    str(repo_path),
                    f"{self.container_id}:/workspace/repo"
                ],
                check=True
            )

    def get_changes(self):
            result = self.execute("git add -A && git diff --cached --binary")
    
            if result["returncode"] != 0:
                raise RuntimeError(result["error"])
    
            return result["output"]