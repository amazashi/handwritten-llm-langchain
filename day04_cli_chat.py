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
                    "你是一个中文 LLM 应用助教。回答要简洁，优先给出可以马上写进代码的建议。"
                    "如果用户问学习路线，请按 dayXX 的方式组织。"
                )
            )
        ]

        initial_question = " ".join(sys.argv[1:]).strip()

        print("=== Day04 settings ===")
        print("feature  : command line chat")
        print("exit     : 输入 exit 或 quit 结束")
        print("status   : ready")
        print()

        if initial_question:
            print(f"you      : {initial_question}")
            print(f"assistant: {ask(llm, history, initial_question)}")
            print()
            print("=== Day04 feedback ===")
            print("status   : one-shot question succeeded")
            return 0

        print("直接输入问题开始聊天。")
        while True:
            user_text = input("you      : ").strip()
            if user_text.lower() in {"exit", "quit"}:
                print("status   : bye")
                return 0
            if not user_text:
                continue
            answer = ask(llm, history, user_text)
            print(f"assistant: {answer}")
            print()
    except KeyboardInterrupt:
        print()
        print("status   : interrupted")
        return 0
    except Exception as exc:
        print("=== Day04 feedback ===")
        print("status   : chat failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
