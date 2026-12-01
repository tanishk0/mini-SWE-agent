import argparse
import logging
import subprocess
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlparse

from agent import Agent
from docker_environment import DockerEnvironment
from model import Model

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a coding task in a project folder or Git repository.")
    parser.add_argument("--repo", help="Local project folder or HTTPS/SSH Git URL")
    parser.add_argument("--task", help="Instructions for the agent (otherwise prompted)")
    parser.add_argument("--workspace", type=Path, help="New clone directory when --repo is a URL")
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--max-runtime", type=int, default=900, help="Task time limit in seconds")
    args = parser.parse_args(argv)
    if args.max_iterations <= 0 or args.max_runtime <= 0:
        parser.error("Task limits must be positive.")
    args.repo = args.repo or input("Repository path or Git URL [current folder]: ").strip() or "."
    args.task = args.task or input("What should the agent do? ").strip()
    if not args.task.strip():
        parser.error("A task is required.")
    return args


def prepare_workspace(repo, destination=None):
    local = Path(repo).expanduser()
    if local.is_dir():
        if destination is not None:
            raise ValueError("--workspace is only used when cloning a Git URL.")
        root = subprocess.run(["git", "-C", str(local), "rev-parse", "--show-toplevel"],
                              capture_output=True, text=True, timeout=15)
        if root.returncode == 0:
            return Path(root.stdout.strip()).resolve()
        error = root.stderr.strip()
        if "not a git repository" not in error.lower() or (local / ".git").exists():
            raise ValueError(f"Cannot open repository {local}: {error}")
        initialized = subprocess.run(["git", "-C", str(local), "init"],
                                     capture_output=True, text=True, timeout=15)
        if initialized.returncode != 0:
            raise ValueError(f"Cannot initialize repository {local}: {initialized.stderr.strip()}")
        print(f"Initialized Git repository in {local.resolve()}")
        return local.resolve()
    if not (repo.startswith(("https://", "ssh://", "git@"))):
        raise ValueError("Repository must be an existing local project folder or HTTPS/SSH Git URL.")
    if destination is None:
        name = Path(urlparse(repo).path).stem or "repo"
        destination = Path("workspaces") / f"{name}-{uuid.uuid4().hex[:8]}"
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise ValueError(f"Clone destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--", repo, str(destination)], check=True, timeout=120)
    return destination


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("agent.log", encoding="utf-8")],
    )
    env = None
    provisioned = False
    try:
        model = Model()
        workspace = prepare_workspace(args.repo, args.workspace)
        print(f"Working repository: {workspace}")
        print("Approved commands edit this folder directly. Review changes with git diff.")
        env = DockerEnvironment(workspace=workspace)
        provisioned = True
        agent = Agent(model, env, max_iterations=args.max_iterations, max_runtime=args.max_runtime)
        response = agent.run(args.task)
        print(response.get("content") or "Task completed.")
    except BaseException:
        logger.exception("Agent execution failed; attempting recovery before cleanup")
        raise
    finally:
        if env is not None:
            try:
                if provisioned:
                    try:
                        changes = env.get_changes()
                        Path("changes.patch").write_text(changes, encoding="utf-8")
                        logger.info("Saved complete patch to changes.patch")
                    except Exception:
                        logger.exception("Patch export failed; attempting workspace copy")
                        try:
                            # Keep recovery outside the mounted repo to avoid copying into itself.
                            destination = Path(tempfile.mkdtemp(prefix="agent-recovery-"))
                            env.save_workspace(destination / "repo")
                            logger.info("Saved recovery workspace to %s", destination.resolve())
                        except Exception:
                            logger.exception("Could not preserve partial changes")
            finally:
                try:
                    env.cleanup()
                except Exception:
                    logger.exception("Container cleanup failed")


if __name__ == "__main__":
    main()
