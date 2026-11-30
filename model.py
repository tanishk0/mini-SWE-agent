import litellm
from tools import BASH_TOOL, WRITE_FILE_TOOL
from dotenv import load_dotenv
load_dotenv()

class Model: 
    def __init__(self, model_name: str):
        self.model_name = model_name

    def query(self, messages: list[dict]):
        request_messages = list(messages)
        for attempt in range(3):
            try:
                response = litellm.completion(
                    model=self.model_name,
                    messages=request_messages,
                    tools=[BASH_TOOL, WRITE_FILE_TOOL],
                    temperature=0
                )
                return response.choices[0].message.model_dump()
            except litellm.BadRequestError as exc:
                if "tool_use_failed" not in str(exc):
                    raise
                if attempt == 2:
                    raise RuntimeError(
                        "The model generated invalid tool calls on all 3 attempts. "
                        "Try a different model or simplify the task."
                    ) from exc
                request_messages.append({
                    "role": "user",
                    "content": (
                        "Your previous response was rejected because its tool call was invalid. "
                        "Generate a fresh call with valid JSON arguments matching the tool schema. "
                        "Use write_file with path and content to create files. "
                        "Keep the implementation minimal; do not use apply_patch."
                    )
                })


