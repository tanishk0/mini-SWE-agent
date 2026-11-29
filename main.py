from model import Model
from agent import Agent
from environment import Environment

model = Model("groq/openai/gpt-oss-120b")
env = Environment()
agent = Agent(model, env)

response = agent.run("List the Python files in the current directory.")

print(response["content"])