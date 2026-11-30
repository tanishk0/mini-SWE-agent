import logging
import tempfile
from pathlib import Path

from agent import Agent
from docker_environment import DockerEnvironment
from model import Model

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("agent.log", encoding="utf-8")],
    )
    env = None
    provisioned = False
    try:
        model = Model("groq/openai/gpt-oss-120b")
        env = DockerEnvironment()
        env.provision_repo("https://github.com/octocat/Hello-World.git")
        provisioned = True
        agent = Agent(model, env)
        response = agent.run("Create calculator.py with functions for addition and subtraction.")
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
                            destination = Path(tempfile.mkdtemp(prefix="agent-recovery-", dir="."))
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
