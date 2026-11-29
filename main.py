from model import Model
from agent import Agent
from environment import Environment

model = Model("groq/openai/gpt-oss-120b")
env = Environment()
agent = Agent(model, env)

response = agent.run("List the files in the current directory.")

actions = agent.parse_tool_calls(response)

print(actions)

from environment import Environment

env = Environment()

result = env.execute("ls -la")

print(result)