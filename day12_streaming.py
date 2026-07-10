import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def normalize_base_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        return base_url
    return f"{base_url}/v1"


def build_llm() -> ChatOpenAI:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = (os.getenv("AGNES_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("AGNES_BASE_URL") or "https://apihub.agnes-ai.com").strip()
    model = (os.getenv("AGNES_CHAT_MODEL") or os.getenv("OPENAI_MODEL") or "agnes-2.0-flash").strip()
    if not api_key:
        raise RuntimeError("Missing API key. Please set AGNES_API_KEY or OPENAI_API_KEY in .env")
    return ChatOpenAI(api_key=api_key, base_url=normalize_base_url(base_url), model=model, temperature=0.2, streaming=True)


def main() -> int:
    try:
        llm = build_llm()
        messages = [
            SystemMessage(content="你是中文 LLM 应用助教。回答要短。"),
            HumanMessage(content="用三句话解释 Streaming 为什么能改善用户体验。"),
        ]

        print("=== Day12 settings ===")
        print("feature  : streaming")
        print("status   : printing tokens as they arrive")
        print()

        print("=== Day12 stream ===")
        full_text = ""
        for chunk in llm.stream(messages):
            if chunk.content:
                full_text += chunk.content
                print(chunk.content, end="", flush=True)
        print()
        print()

        print("=== Day12 feedback ===")
        print("status   : streaming succeeded")
        print(f"chars    : {len(full_text)}")
        return 0
    except Exception as exc:
        print("=== Day12 feedback ===")
        print("status   : streaming failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
