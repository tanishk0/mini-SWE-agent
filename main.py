from model import Model
from agent import Agent

model = Model("groq/openai/gpt-oss-120b")
agent = Agent(model)

response = agent.run("List the files in the current directory.")
print(response)
