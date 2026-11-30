import logging
import os
import time

import litellm
from dotenv import load_dotenv
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from tools import BASH_TOOL, WRITE_FILE_TOOL

load_dotenv()
logger = logging.getLogger(__name__)

# LiteLLM handles the provider APIs; this is only a model-to-key mapping.
API_KEY_VARS = {
    "groq": "GROQ_API_KEY",
    "nvidia_nim": "NVIDIA_NIM_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "zai": "ZAI_API_KEY",
}


class Model:
    def __init__(self, model_name: str | None = None, max_api_attempts=3, request_timeout=60):
        if max_api_attempts < 1 or request_timeout <= 0:
            raise ValueError("API attempts and request timeout must be positive.")
        self.model_name = (model_name if model_name is not None else
                           os.getenv("MODEL_NAME", "groq/openai/gpt-oss-120b")).strip()
        provider, separator, name = self.model_name.partition("/")
        if provider not in API_KEY_VARS or not separator or not name.strip():
            raise ValueError(
                "MODEL_NAME must use groq/<model>, nvidia_nim/<model>, "
                "deepseek/<model>, or zai/<glm-model>."
            )
        key_var = API_KEY_VARS[provider]
        self.api_key = os.getenv(key_var, "").strip()
        if not self.api_key:
            raise ValueError(f"Set {key_var} in .env for model {self.model_name}.")
        self.max_api_attempts = max_api_attempts
        self.request_timeout = request_timeout

    @staticmethod
    def is_tool_error(exc):
        return isinstance(exc, litellm.BadRequestError) and "tool_use_failed" in str(exc)

    @classmethod
    def is_retryable(cls, exc):
        return cls.is_tool_error(exc) or isinstance(exc, (
            litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout,
            litellm.InternalServerError, litellm.ServiceUnavailableError,
        ))

    def query(self, messages: list[dict], deadline=None):
        request_messages = list(messages)

        def remaining():
            seconds = self.request_timeout if deadline is None else deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("Agent runtime limit reached during an LLM call.")
            return min(self.request_timeout, seconds)

        def before_sleep(state):
            delay = float(state.next_action.sleep)
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise TimeoutError("Agent runtime limit leaves no time for another API retry.")
            logger.warning("Retrying LLM call after %s (attempt %s/%s, delay %.1fs)",
                           type(state.outcome.exception()).__name__, state.attempt_number,
                           self.max_api_attempts, delay)

        # One shared budget covers transient failures and rejected tool calls.
        retries = Retrying(
            stop=stop_after_attempt(self.max_api_attempts),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(self.is_retryable),
            before_sleep=before_sleep, reraise=True,
        )
        for attempt in retries:
            with attempt:
                timeout = remaining()
                logger.info("LLM call model=%s attempt=%s/%s messages=%s timeout=%.1fs",
                            self.model_name, attempt.retry_state.attempt_number,
                            self.max_api_attempts, len(request_messages), timeout)
                try:
                    response = litellm.completion(
                        model=self.model_name, api_key=self.api_key, messages=request_messages,
                        tools=[BASH_TOOL, WRITE_FILE_TOOL], temperature=0,
                        timeout=timeout, num_retries=0,
                    )
                    remaining()
                    message = response.choices[0].message.model_dump()
                    logger.info("LLM response tool_calls=%s", len(message.get("tool_calls") or []))
                    return message
                except Exception as exc:
                    logger.error("LLM call failed: %s", type(exc).__name__)
                    if self.is_tool_error(exc):
                        request_messages.append({
                            "role": "user",
                            "content": (
                                "Your tool call was rejected. Generate valid JSON arguments matching "
                                "the tool schema. Use write_file with path and content to create files. "
                                "Keep the implementation minimal; do not use apply_patch."
                            ),
                        })
                    raise
