from model import Model
from agent import Agent
from docker_environment import DockerEnvironment

model = Model("groq/openai/gpt-oss-120b")
env = DockerEnvironment()

try:
    env.provision_repo(
        "https://github.com/octocat/Hello-World.git"
    )

    agent = Agent(model, env)

    response = agent.run(
        "Create calculator.py with functions for addition and subtraction."
    )
    changes = env.get_changes()

    with open("changes.patch", "w", encoding="utf-8") as file:
        file.write(changes)

    print(changes)

    print(response["content"])

finally:
    env.cleanup()