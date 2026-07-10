import json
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
    return ChatOpenAI(api_key=api_key, base_url=normalize_base_url(base_url), model=model, temperature=0.1)


def extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON: {text}")
    return json.loads(text[start : end + 1])


def validate_plan(data: dict) -> None:
    if not isinstance(data.get("day"), int):
        raise ValueError("day must be an integer")
    if not isinstance(data.get("title"), str):
        raise ValueError("title must be a string")
    if not isinstance(data.get("tasks"), list) or not data["tasks"]:
        raise ValueError("tasks must be a non-empty list")


def main() -> int:
    try:
        llm = build_llm()
        messages = [
            SystemMessage(
                content=(
                    "只返回 JSON，不要 Markdown。"
                    "格式：{\"day\":11,\"title\":\"标题\",\"tasks\":[\"任务1\",\"任务2\"],\"check\":\"验证方式\"}"
                )
            ),
            HumanMessage(content="给我生成 Structured Output 这一天的学习计划。"),
        ]

        print("=== Day11 settings ===")
        print("feature  : structured output")
        print("schema   : day, title, tasks, check")
        print()

        data = extract_json(llm.invoke(messages).content)
        validate_plan(data)

        print("=== Day11 feedback ===")
        print("status   : structured output succeeded")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print("=== Day11 feedback ===")
        print("status   : structured output failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
