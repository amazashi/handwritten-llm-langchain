import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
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
    return ChatOpenAI(api_key=api_key, base_url=normalize_base_url(base_url), model=model, temperature=0.2)


def add_context(inputs: dict) -> dict:
    return {
        **inputs,
        "context": "Chains 的价值是把提示词、模型、解析器和自定义步骤串成稳定流水线。",
    }


def main() -> int:
    try:
        llm = build_llm()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是中文 LLM 应用助教。只输出三条要点。"),
                ("human", "问题：{question}\n上下文：{context}"),
            ]
        )
        chain = RunnableLambda(add_context) | prompt | llm | StrOutputParser()

        question = "为什么应用里需要 Chains？"
        print("=== Day09 settings ===")
        print("feature  : chains")
        print(f"question : {question}")
        print()

        answer = chain.invoke({"question": question})

        print("=== Day09 feedback ===")
        print("status   : chain succeeded")
        print(answer)
        return 0
    except Exception as exc:
        print("=== Day09 feedback ===")
        print("status   : chain failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
