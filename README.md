# Handwritten LLM App

Minimal Python + LangChain scripts for learning how to build an LLM app by hand.

Total: 13 days. See `LEARNING_PLAN.md` for the full schedule.

- Day01: connect to an OpenAI-compatible Agnes chat model.
- Day02: use a prompt template and a tiny LangChain chain.
- Day03: keep simple chat memory across two turns.
- Day04: run a tiny command line chat app.
- Day05: let the model choose and call a local Python tool.
- Day06: split raw text into small document chunks.
- Day07: build a tiny embeddings + vector search demo.
- Day08: wrap vector search as a retriever.
- Day09: compose a LangChain runnable pipeline.
- Day10: build a minimal agent action loop.
- Day11: request and validate structured JSON output.
- Day12: stream model output token by token.
- Day13: attach callbacks for monitoring and debugging.

Run:

```powershell
cd E:\yunxiang\handwritten-llm-app
python day01_connect_llm.py
python day02_prompt_template.py
python day03_chat_memory.py
python day04_cli_chat.py "day04 应该验证什么？"
python day05_tool_call.py
python day06_document_processing.py
python day07_embeddings_vectorstore.py
python day08_retriever.py
python day09_chains.py
python day10_agent.py
python day11_structured_output.py
python day12_streaming.py
python day13_callbacks.py
```
