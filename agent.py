from model import Model
import json
import shlex
from environment import Environment
from prompts import SYSTEM_PROMPT
from docker_environment import DockerEnvironment

class Agent:
    def __init__(self, model: Model, env: DockerEnvironment):
        self.model = model
        self.env = env
        self.messages = []

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content
        })

    def query(self):
        response = self.model.query(self.messages)
        self.messages.append(response)
        return response

    def run(self, task: str):
        self.messages = []

        self.add_message("system", SYSTEM_PROMPT)
        self.add_message("user", task)

        for _ in range(15):
            response = self.query()

            actions = self.parse_tool_calls(response)
            if not actions: 
                return response

            results = self.execute_actions(actions)

            self.add_tool_results(results)

        raise RuntimeError("Agent reached maximum iteration limit.")

    
    def parse_tool_calls(self, response: dict):
        tool_calls = response.get("tool_calls") or []
        actions = []

        for tool_call in tool_calls:
            action = {"tool_call_id": tool_call["id"]}
            try:
                name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"]["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be an object.")
                if name == "bash":
                    if not isinstance(args.get("command"), str):
                        raise ValueError("bash requires a command string.")
                    command = args["command"]
                elif name == "write_file":
                    if not all(isinstance(args.get(key), str) for key in ("path", "content")):
                        raise ValueError("write_file requires path and content strings.")
                    script = (
                        "from pathlib import Path; import sys; "
                        "root = Path.cwd().resolve(); path = (root / sys.argv[1]).resolve(); "
                        "assert path.is_relative_to(root) and path != root, 'Path must be inside the repository'; "
                        "path.parent.mkdir(parents=True, exist_ok=True); "
                        "path.write_text(sys.argv[2], encoding='utf-8')"
                    )
                    command = shlex.join(["python", "-c", script, args["path"], args["content"]])
                else:
                    raise ValueError(f"Unknown tool: {name}")
                action["command"] = command
            except (ValueError, KeyError, TypeError) as exc:
                action["error"] = f"Invalid tool call: {exc}"
            actions.append(action)

        return actions

    def execute_actions(self, actions: list[dict]):
        results = []
        for action in actions:
            if "error" in action:
                result = {"output": "", "error": action["error"], "returncode": -1}
            else:
                command = action["command"]
                approval = input(f"Execute '{command}?'(y/N):")
                if approval.strip().lower() == "y":
                    result = self.env.execute(command)
                else:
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
            print(result["error"])
        return results

    def add_tool_results(self, results: list[dict]):
        for result in results:
            self.messages.append({
                "role": "tool",
                "tool_call_id": result["tool_call_id"],
                "content": json.dumps(result["result"])
            })
