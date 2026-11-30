import json
import logging
import shlex
import time

from docker_environment import DockerEnvironment
from environment import truncate_output
from model import Model
from prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class Agent:
    def __init__(self, model: Model, env: DockerEnvironment, max_iterations=15,
                 max_runtime=300, command_timeout=30, max_tool_errors=3,
                 max_output_chars=8000):
        if min(max_iterations, max_runtime, command_timeout, max_tool_errors, max_output_chars) <= 0:
            raise ValueError("Agent limits must be positive.")
        self.model = model
        self.env = env
        self.messages = []
        self.max_iterations = max_iterations
        self.max_runtime = max_runtime
        self.command_timeout = command_timeout
        self.max_tool_errors = max_tool_errors
        self.max_output_chars = max_output_chars
        self.deadline = None

    def remaining_time(self):
        remaining = self.max_runtime if self.deadline is None else self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Agent reached maximum runtime limit.")
        return remaining

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content
        })

    def query(self):
        self.remaining_time()
        response = self.model.query(self.messages, deadline=self.deadline)
        self.remaining_time()
        self.messages.append(response)
        return response

    def run(self, task: str):
        self.messages = []
        self.deadline = time.monotonic() + self.max_runtime
        tool_errors = 0

        self.add_message("system", SYSTEM_PROMPT)
        self.add_message("user", task)

        for iteration in range(self.max_iterations):
            logger.info("Agent iteration %s/%s", iteration + 1, self.max_iterations)
            response = self.query()

            actions = self.parse_tool_calls(response)
            if not actions:
                return response

            results = self.execute_actions(actions)

            self.add_tool_results(results)
            if any("error" in action for action in actions):
                tool_errors += 1
                logger.warning("Invalid tool-call round %s/%s; returning feedback to the model",
                               tool_errors, self.max_tool_errors)
                if tool_errors >= self.max_tool_errors:
                    raise RuntimeError("Agent reached maximum consecutive invalid tool-call rounds.")
            else:
                tool_errors = 0

        raise RuntimeError("Agent reached maximum iteration limit.")

    def parse_tool_calls(self, response: dict):
        tool_calls = response.get("tool_calls") or []
        actions = []

        for tool_call in tool_calls:
            # A missing ID cannot be answered with a valid tool-result message.
            if (not isinstance(tool_call, dict)
                    or not isinstance(tool_call.get("id"), str) or not tool_call["id"]):
                raise RuntimeError("Model returned a tool call without a valid ID.")
            action = {"tool_call_id": tool_call["id"]}
            try:
                if tool_call.get("type", "function") != "function":
                    raise ValueError("Only function tools are supported.")
                name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"]["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be an object.")
                if name == "bash":
                    if set(args) != {"command"}:
                        raise ValueError("bash requires only command.")
                    if not isinstance(args.get("command"), str):
                        raise ValueError("bash requires a command string.")
                    if not args["command"].strip() or "\x00" in args["command"]:
                        raise ValueError("command must be nonempty and cannot contain NUL.")
                    command = args["command"]
                elif name == "write_file":
                    if set(args) != {"path", "content"}:
                        raise ValueError("write_file requires only path and content.")
                    if not all(isinstance(args.get(key), str) for key in ("path", "content")):
                        raise ValueError("write_file requires path and content strings.")
                    if not args["path"].strip() or "\x00" in args["path"] or "\x00" in args["content"]:
                        raise ValueError("path must be nonempty; arguments cannot contain NUL.")
                    script = (
                        "from pathlib import Path; import sys; "
                        "root = Path.cwd().resolve(); path = (root / sys.argv[1]).resolve(); "
                        "assert not Path(sys.argv[1]).is_absolute() and "
                        "path.is_relative_to(root) and path != root, "
                        "'Path must be relative and inside the repository'; "
                        "path.parent.mkdir(parents=True, exist_ok=True); "
                        "path.write_text(sys.argv[2], encoding='utf-8')"
                    )
                    command = shlex.join(["python", "-c", script, args["path"], args["content"]])
                else:
                    raise ValueError(f"Unknown tool: {name}")
                action["command"] = command
            except (ValueError, KeyError, TypeError) as exc:
                action["error"] = f"Invalid tool call: {exc}"
                logger.warning("%s", action["error"])
            actions.append(action)

        return actions

    def execute_actions(self, actions: list[dict]):
        results = []
        for action in actions:
            self.remaining_time()
            if "error" in action:
                result = {"output": "", "error": action["error"], "returncode": -1}
            else:
                command = action["command"]
                approval = input(f"Execute '{command}?'(y/N):")
                self.remaining_time()
                if approval.strip().lower() == "y":
                    result = self.env.execute(command, timeout=min(self.command_timeout, self.remaining_time()))
                else:
                    logger.info("Command rejected by user")
                    result = {
                        "output": "",
                        "error": "Command rejected by user.",
                        "returncode": -1
                    }

            results.append({
                "tool_call_id" : action["tool_call_id"],
                "result": result
            })
            print(result["returncode"])
            print(result["output"][:500])
            print(truncate_output(result["error"], 500))
        return results

    def add_tool_results(self, results: list[dict]):
        for result in results:
            bounded = dict(result["result"])
            for key in ("output", "error"):
                bounded[key] = truncate_output(bounded[key], self.max_output_chars)
            self.messages.append({
                "role": "tool",
                "tool_call_id": result["tool_call_id"],
                "content": json.dumps(bounded)
            })
