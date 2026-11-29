from model import Model
import json
from environment import Environment

class Agent:
    def __init__(self, model: Model, env: Environment):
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

        self.add_message("system", "You are a helpful coding assistant.")
        self.add_message("user", task)

        while True:
            response = self.query()

            actions = self.parse_tool_calls(response)
            if not actions: 
                return response

            results = self.execute_actions(actions)

            self.add_tool_results(results)

    def parse_tool_calls(self, response: dict):
        tool_calls = response.get("tool_calls") or []
        actions = []

        for tool_call in tool_calls:
            args = json.loads(tool_call["function"]["arguments"])

            actions.append({
                "command": args["command"],
                "tool_call_id": tool_call["id"]
            })

        return actions

    def execute_actions(self, actions: list[dict]):
        results = []
        for action in actions:
            command = action["command"]

            approval = input(f"Execute '{command}?'(y/N):")
            result = self.env.execute(command)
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

        return results

    def add_tool_results(self, results: list[dict]):
        results = []
        for result in results:
            response = {
                "role" : "tool",
                "tool_call_id" : result("tool_call_id"),
                "content" : json.dumps(results["result"])
            }
            self.messages.append(response)

        