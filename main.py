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
        "Explore the repository and explain what it contains."
    )

    print(response["content"])

finally:
    env.cleanup()