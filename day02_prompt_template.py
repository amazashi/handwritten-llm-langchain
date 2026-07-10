import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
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
        temperature=0.2,
        timeout=120,
        max_retries=1,
    )


def main() -> int:
    try:
        llm = build_llm()

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是一个中文 LLM 应用助教，回答要短、清楚、可执行。"),
                (
                    "human",
                    "我正在学习手写 LLM 应用。今天主题是：{topic}。\n"
                    "请按这个格式回答：\n"
                    "目标：一句话\n"
                    "步骤：三条以内\n"
                    "检查：一条可运行的验证方式",
                ),
            ]
        )
        chain = prompt | llm

        inputs = {"topic": "用 Prompt Template 把用户输入变成稳定提示词"}

        print("=== Day02 settings ===")
        print("feature  : prompt template + chain")
        print(f"topic    : {inputs['topic']}")
        print("status   : template ready, sending request")
        print()

        response = chain.invoke(inputs)

        print("=== Day02 feedback ===")
        print("status   : model call succeeded")
        print(response.content)
        return 0
    except Exception as exc:
        print("=== Day02 feedback ===")
        print("status   : model call failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
