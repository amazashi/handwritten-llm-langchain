import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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

    return ChatOpenAI(
        api_key=api_key,
        base_url=normalize_base_url(base_url),
        model=model,
        temperature=0.3,
        timeout=120,
        max_retries=1,
    )


def ask(llm: ChatOpenAI, history: list, user_text: str) -> str:
    history.append(HumanMessage(content=user_text))
    response = llm.invoke(history)
    history.append(AIMessage(content=response.content))
    return response.content


def main() -> int:
    try:
        llm = build_llm()
        history = [
            SystemMessage(
                content=(
                    "你是一个中文 LLM 应用助教。你要记住用户前面说过的信息，"
                    "回答简短，并把建议落到下一步代码实践。"
                )
            )
        ]

        questions = [
            "我在做一个手写 LLM 应用，day01 已经连通模型，day02 学了提示词模板。请记住这个进度。",
            "基于刚才的进度，day03 最小可用的目标应该是什么？",
        ]

        print("=== Day03 settings ===")
        print("feature  : simple chat memory")
        print("turns    : 2")
        print("status   : memory initialized, starting conversation")
        print()

        for index, question in enumerate(questions, start=1):
            print(f"--- user turn {index} ---")
            print(question)
            print()
            answer = ask(llm, history, question)
            print(f"--- assistant turn {index} ---")
            print(answer)
            print()

        print("=== Day03 feedback ===")
        print("status   : conversation succeeded")
        print(f"messages : {len(history)} messages kept in memory")
        return 0
    except Exception as exc:
        print("=== Day03 feedback ===")
        print("status   : conversation failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
