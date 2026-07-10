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


def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if any(char not in allowed for char in expression):
        raise ValueError("Only simple math expressions are allowed")
    return str(eval(expression, {"__builtins__": {}}, {}))


def extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON: {text}")
    return json.loads(text[start : end + 1])


def main() -> int:
    try:
        llm = build_llm()
        task = "请计算 18 * 7 + 6，然后告诉我结果。"
        planner_messages = [
            SystemMessage(
                content=(
                    "你是一个极简 Agent 调度器，只能返回 JSON。"
                    "格式：{\"action\":\"calculator\",\"args\":{\"expression\":\"数学表达式\"}}"
                )
            ),
            HumanMessage(content=task),
        ]

        print("=== Day10 settings ===")
        print("feature  : agent decides action")
        print(f"task     : {task}")
        print()

        action = extract_json(llm.invoke(planner_messages).content)
        result = calculator(action["args"]["expression"])

        final_messages = [
            SystemMessage(content="你是中文 LLM 应用助教。基于工具结果给出最终回答。"),
            HumanMessage(content=f"用户任务：{task}\nAgent 动作：{json.dumps(action, ensure_ascii=False)}\n工具结果：{result}"),
        ]
        answer = llm.invoke(final_messages).content

        print("=== Day10 action ===")
        print(json.dumps(action, ensure_ascii=False, indent=2))
        print()
        print("=== Day10 feedback ===")
        print("status   : agent run succeeded")
        print(f"answer   : {answer}")
        return 0
    except Exception as exc:
        print("=== Day10 feedback ===")
        print("status   : agent run failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
