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


def mask_secret(value: str) -> str:
    if not value:
        return "missing"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def build_llm() -> ChatOpenAI:
    load_dotenv(Path(__file__).with_name(".env"))

    api_key = (
        os.getenv("AGNES_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    base_url = (
        os.getenv("OPENAI_BASE_URL")
        or os.getenv("AGNES_BASE_URL")
        or "https://apihub.agnes-ai.com"
    ).strip()
    model = (
        os.getenv("AGNES_CHAT_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "agnes-2.0-flash"
    ).strip()

    if not api_key:
        raise RuntimeError("Missing API key. Please set AGNES_API_KEY or OPENAI_API_KEY in .env")

    base_url = normalize_base_url(base_url)

    print("=== Day01 settings ===")
    print(f"model    : {model}")
    print(f"base_url : {base_url}")
    print(f"api_key  : {mask_secret(api_key)}")
    print("status   : settings loaded, ready to call the model")
    print()

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=0.2,
        timeout=120,
        max_retries=1,
    )


def main() -> int:
    try:
        llm = build_llm()
        prompt = "用一句中文告诉我：语言模型连接成功后，第一天最应该验证什么？"
        messages = [
            SystemMessage(content="你是一个简洁、友好的 LLM 应用助教。"),
            HumanMessage(content=prompt),
        ]

        print("=== Day01 request ===")
        print(prompt)
        print()

        response = llm.invoke(messages)

        print("=== Day01 feedback ===")
        print("status   : model call succeeded")
        print(f"response : {response.content}")
        return 0
    except Exception as exc:
        print("=== Day01 feedback ===")
        print("status   : model call failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
