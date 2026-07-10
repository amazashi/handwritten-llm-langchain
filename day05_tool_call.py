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

    return ChatOpenAI(
        api_key=api_key,
        base_url=normalize_base_url(base_url),
        model=model,
        temperature=0.1,
        timeout=120,
        max_retries=1,
    )


def count_text_chars(text: str) -> dict:
    return {"text": text, "chars": len(text), "words": len(text.split())}


def make_day_plan(topic: str) -> dict:
    return {
        "topic": topic,
        "steps": [
            f"先写一个最小脚本验证：{topic}",
            "打印输入、设置和模型反馈",
            "保留一条可以重复运行的测试命令",
        ],
    }


TOOLS = {
    "count_text_chars": count_text_chars,
    "make_day_plan": make_day_plan,
}


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON: {text}")
    return json.loads(cleaned[start : end + 1])


def choose_tool(llm: ChatOpenAI, user_task: str) -> dict:
    tool_list = "\n".join(f"- {name}" for name in TOOLS)
    messages = [
        SystemMessage(
            content=(
                "你是工具选择器，只能返回 JSON，不要解释。\n"
                "JSON 格式：{\"tool\": \"工具名\", \"args\": {\"参数名\": \"参数值\"}}\n"
                f"可用工具：\n{tool_list}\n"
                "如果用户要统计文本长度，选 count_text_chars，参数 text。\n"
                "如果用户要学习计划，选 make_day_plan，参数 topic。"
            )
        ),
        HumanMessage(content=user_task),
    ]
    response = llm.invoke(messages)
    return extract_json(response.content)


def summarize_tool_result(llm: ChatOpenAI, user_task: str, tool_name: str, tool_result: dict) -> str:
    messages = [
        SystemMessage(content="你是中文 LLM 应用助教。请基于工具结果给用户一个简短反馈。"),
        HumanMessage(
            content=(
                f"用户任务：{user_task}\n"
                f"工具名：{tool_name}\n"
                f"工具结果：{json.dumps(tool_result, ensure_ascii=False)}"
            )
        ),
    ]
    return llm.invoke(messages).content


def main() -> int:
    try:
        llm = build_llm()
        user_task = " ".join(sys.argv[1:]).strip() or "给我做一个 day06 学习计划，主题是把聊天记录保存到文件"

        print("=== Day05 settings ===")
        print("feature  : model chooses a local tool")
        print(f"task     : {user_task}")
        print("status   : asking model to choose a tool")
        print()

        decision = choose_tool(llm, user_task)
        tool_name = decision.get("tool")
        tool_args = decision.get("args", {})
        if tool_name not in TOOLS:
            raise RuntimeError(f"Unknown tool: {tool_name}")

        print("=== Day05 tool decision ===")
        print(json.dumps(decision, ensure_ascii=False, indent=2))
        print()

        tool_result = TOOLS[tool_name](**tool_args)
        answer = summarize_tool_result(llm, user_task, tool_name, tool_result)

        print("=== Day05 feedback ===")
        print("status   : tool call succeeded")
        print(f"tool     : {tool_name}")
        print(f"result   : {json.dumps(tool_result, ensure_ascii=False)}")
        print(f"response : {answer}")
        return 0
    except Exception as exc:
        print("=== Day05 feedback ===")
        print("status   : tool call failed")
        print(f"error    : {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
