import litellm
from tools import BASH_TOOL
from dotenv import load_dotenv
load_dotenv()

class Model: 
    def __init__(self, model_name: str):
        self.model_name = model_name

    def query(self, messages: list[dict]):
        response = litellm.completion(
            model = self.model_name,
            messages= messages,
            tools=[BASH_TOOL]
        )

        return response.choices[0].message.model_dump()


