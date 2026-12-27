"""Runs queries.json in three modes: one-shot, naive RAG and the agent."""

import json
import time
from pathlib import Path

from agent.loop import run_agent
from baseline import one_shot_answer, rag_answer
from eval.citations import check_citations
from kb.tools import KnowledgeTools, build_tools

HERE = Path(__file__).parent


def run_one_shot(query: str, tools: KnowledgeTools) -> dict:
    return {"answer": one_shot_answer(query), "llm_calls": 1, "observations": []}


def run_rag(query: str, tools: KnowledgeTools) -> dict:
    answer, fragments = rag_answer(query, tools)

    return {"answer": answer, "llm_calls": 1, "observations": [fragments]}


def run_kb_agent(query: str, tools: KnowledgeTools) -> dict:
    state = run_agent(query, tools)

    return {
        "answer": state.final_answer,
        "llm_calls": state.llm_calls,
        "observations": state.observations,
        "actions": [[r["action"], r["arguments"]] for r in state.trace[:-1]],
    }


def main() -> None:
    tools = build_tools()
    queries = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    results = {}

    for mode, run in [("oneshot", run_one_shot), ("rag", run_rag), ("agent", run_kb_agent)]:
        results[mode] = []
        for item in queries:
            calls = tools.store.embedder.calls
            started = time.perf_counter()
            result = run(item["query"], tools)

            result["seconds"] = round(time.perf_counter() - started, 2)
            result["embedding_calls"] = tools.store.embedder.calls - calls
            result["citations"] = check_citations(result["answer"], result["observations"])
            results[mode].append({**item, **result})
            print(mode, item["type"], result["llm_calls"], result["seconds"], result["citations"])

    path = HERE / "experiment.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
