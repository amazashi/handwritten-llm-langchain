import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class TimingCallback(BaseCallbackHandler):
    def __init__(self):
        self.started_at = None

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.started_at = time.perf_counter()
        print("callback : llm started")
        print(f"prompts  : {len(prompts)}")

    def on_llm_end(self, response, **kwargs):
        elapsed = time.perf_counter() - self.started_at
        print(f"callback : llm ended in {elapsed:.2f}s")

    def on_llm_error(self, error, **kwargs):
        print(f"callback : llm error: {error}")


def normalize_base_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        return base_url
    return f"{base_url}/v1"


def build_llm(callbacks: list[BaseCallbackHandler]) -> ChatOpenAI:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = (os.getenv("AGNES_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("AGNES_BASE_URL") or "https://apihub.agnes-ai.com").strip()
    model = (os.getenv("AGNES_CHAT_MODEL") or os.getenv("OPENAI_MODEL") or "agnes-2.0-flash").strip()
    if not api_key:
        raise RuntimeError("Missing API key. Please set AGNES_API_KEY or OPENAI_API_KEY in .env")
    return ChatOpenAI(
        api_key=api_key,
        base_url=normalize_base_url(base_url),
        model=model,
        temperature=0.2,
        callbacks=callbacks,
    )


def main() -> int:
    try:
        callback = TimingCallback()
        llm = build_llm([callback])
        messages = [
            SystemMessage(content="你是中文 LLM 应用助教。"),
            HumanMessage(content="用一句话说明 Callbacks 在 LLM 应用里有什么用。"),
        ]

        print("=== Day13 settings ===")
        print("feature  : callbacks")
        print("status   : callback attached")
        print()

        response = llm.invoke(messages)

        print()
        print("=== Day13 feedback ===")
        print("status   : callback demo succeeded")
        print(f"response : {response.content}")
        return 0
    except Exception as exc:
        print("=== Day13 feedback ===")
        print("status   : callback demo failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
