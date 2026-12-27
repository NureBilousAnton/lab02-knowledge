import argparse
import json
import time
from pathlib import Path

from agent.loop import run_agent
from agent.state import AgentState
from baseline import one_shot_answer, rag_answer
from kb.tools import build_tools


def print_step(record: dict) -> None:
    print(f"STEP {record['step']}: {record['action']}")
    print(f"  why: {record['decision_summary']}")

    # The answer of the last step is printed after the loop.
    if record["observation"] is not None:
        print(f"  arguments: {record['arguments']}")
        for line in record["observation"].splitlines():
            if line.startswith(("<fragment", "<note", "NOT_FOUND", "ERROR")):
                print(f"  {line}")


def save_trace(state: AgentState, embedding_calls: int) -> Path:
    path = Path("traces") / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(exist_ok=True)

    payload = {
        "goal": state.goal,
        "stop_reason": state.stop_reason,
        "steps": state.step,
        "llm_calls": state.llm_calls,
        "embedding_calls": embedding_calls,
        "final_answer": state.final_answer,
        "trace": state.trace,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian і Chroma")
    parser.add_argument("goal", help="запит у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    args = parser.parse_args()

    started = time.perf_counter()

    if args.mode == "oneshot":
        print(one_shot_answer(args.goal))
        return

    tools = build_tools()
    if args.mode == "rag":
        answer, _ = rag_answer(args.goal, tools)
        print(answer)
        return

    state = run_agent(args.goal, tools, on_step=print_step)
    embedding_calls = tools.store.embedder.calls

    print(f"\n{state.final_answer}\n")
    print(
        f"steps: {state.step}, LLM calls: {state.llm_calls}, embedding calls: {embedding_calls}, "
        f"stop: {state.stop_reason}, time: {time.perf_counter() - started:.2f} s"
    )
    print(f"trace: {save_trace(state, embedding_calls)}")


if __name__ == "__main__":
    main()
