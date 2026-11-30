import logging
import subprocess

logger = logging.getLogger(__name__)


def truncate_output(text: str, limit: int):
    """Keep the beginning and end, including the marker within the limit."""
    if len(text) <= limit:
        return text
    marker = "\n... [output truncated] ...\n"
    if limit <= len(marker):
        return marker[:limit]
    available = limit - len(marker)
    return text[:available // 2] + marker + text[-(available - available // 2):]


def run_command(args, timeout):
    """Return failures and partial timeout output in the usual tool format."""
    logger.info("Executing: %s", truncate_output(repr(args), 2000))
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        response = {"output": result.stdout, "error": result.stderr, "returncode": result.returncode}
    except subprocess.TimeoutExpired as exc:
        def as_text(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
        response = {
            "output": as_text(exc.stdout),
            "error": as_text(exc.stderr) + f"\nCommand timed out after {timeout:.1f} seconds. Use a shorter command.",
            "returncode": 124,
        }
    except OSError as exc:
        response = {"output": "", "error": f"Could not start command: {exc}", "returncode": -1}
    logger.info("Command result code=%s stdout=%s stderr=%s", response["returncode"],
                truncate_output(response["output"], 1000), truncate_output(response["error"], 1000))
    return response


class Environment:
    def execute(self, command: str, timeout=30):
        return run_command(["bash", "-c", command], timeout)
