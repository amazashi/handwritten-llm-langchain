# Handwritten LLM App Learning Plan


| Day | 内容 | 文件 |
| --- | --- | --- |
| Day01 | Models：连接语言模型 | [day01_connect_llm.py](E:/yunxiang/handwritten-llm-app/day01_connect_llm.py) |
| Day02 | Prompts：提示词模板 | [day02_prompt_template.py](E:/yunxiang/handwritten-llm-app/day02_prompt_template.py) |
| Day03 | Memory：短期对话记忆 | [day03_chat_memory.py](E:/yunxiang/handwritten-llm-app/day03_chat_memory.py) |
| Day04 | CLI App：命令行聊天应用 | [day04_cli_chat.py](E:/yunxiang/handwritten-llm-app/day04_cli_chat.py) |
| Day05 | Tools：调用本地工具 | [day05_tool_call.py](E:/yunxiang/handwritten-llm-app/day05_tool_call.py) |
| Day06 | Document Processing：文档切块 | [day06_document_processing.py](E:/yunxiang/handwritten-llm-app/day06_document_processing.py) |
| Day07 | Embeddings + VectorStore：向量搜索 | [day07_embeddings_vectorstore.py](E:/yunxiang/handwritten-llm-app/day07_embeddings_vectorstore.py) |
| Day08 | Retrievers：检索器 | [day08_retriever.py](E:/yunxiang/handwritten-llm-app/day08_retriever.py) |
| Day09 | Chains：流水线 | [day09_chains.py](E:/yunxiang/handwritten-llm-app/day09_chains.py) |
| Day10 | Agents：自主调度工具 | [day10_agent.py](E:/yunxiang/handwritten-llm-app/day10_agent.py) |
| Day11 | Structured Output：结构化 JSON 输出 | [day11_structured_output.py](E:/yunxiang/handwritten-llm-app/day11_structured_output.py) |
| Day12 | Streaming：实时流式输出 | [day12_streaming.py](E:/yunxiang/handwritten-llm-app/day12_streaming.py) |
| Day13 | Callbacks：监控和调试 | [day13_callbacks.py](E:/yunxiang/handwritten-llm-app/day13_callbacks.py) |

Total: 13 days.

| Day | Component | Goal | Code |
| --- | --- | --- | --- |
| Day01 | Models | Connect to the chat model and verify one response. | `day01_connect_llm.py` |
| Day02 | Prompts | Use a prompt template to make instructions stable. | `day02_prompt_template.py` |
| Day03 | Memory | Keep short conversation history. | `day03_chat_memory.py` |
| Day04 | CLI App | Turn the model call into a tiny command line app. | `day04_cli_chat.py` |
| Day05 | Tools | Let the model choose and call a local Python tool. | `day05_tool_call.py` |
| Day06 | Document Processing | Split raw text into small document chunks. | `day06_document_processing.py` |
| Day07 | Embeddings + VectorStore | Turn text into vectors and search similar chunks. | `day07_embeddings_vectorstore.py` |
| Day08 | Retrievers | Wrap vector search as a retriever interface. | `day08_retriever.py` |
| Day09 | Chains | Compose context, prompt, model, and parser as a pipeline. | `day09_chains.py` |
| Day10 | Agents | Let the model decide the next action and use a tool. | `day10_agent.py` |
| Day11 | Structured Output | Ask the model for JSON and validate the shape. | `day11_structured_output.py` |
| Day12 | Streaming | Print model output as it arrives. | `day12_streaming.py` |
| Day13 | Callbacks | Monitor model start, end, error, and timing. | `day13_callbacks.py` |
