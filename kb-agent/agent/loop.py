import time
from collections.abc import Callable

from kb.tools import KnowledgeTools

from .errors import DecisionError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision

MAX_STEPS = 8

DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools) -> str | None:
    arguments = decision["arguments"]

    match decision["action"]:
        case "search_knowledge":
            return tools.search_knowledge(arguments["query"], arguments.get("tag"))
        case "read_note":
            return tools.read_note(arguments["path"])
        case "finish":
            state.final_answer = arguments["answer"]
            state.finished = True
            state.stop_reason = "finish"
            return None
        case action:
            raise DecisionError(f"no handler for action {action!r}")


def reject_repeat(decision: dict, state: AgentState) -> None:
    done = [(record["action"], record["arguments"]) for record in state.trace]
    if (decision["action"], decision["arguments"]) in done:
        raise DecisionError("this action was already done, use its result or finish")


def run_step(state: AgentState, tools: KnowledgeTools, decide: DecideFn, max_steps: int) -> dict:
    state.step += 1
    state.llm_calls += 1
    decision: dict = {}
    started = time.perf_counter()

    try:
        decision = decide(state.goal, state.observations, state.step, max_steps)
        validate_decision(decision)
        reject_repeat(decision, state)
        observation = execute_action(decision, state, tools)
    except DecisionError as error:
        observation = f"ERROR: {error}"

    if observation is not None:
        state.observations.append(observation)

    return {
        "step": state.step,
        "action": decision.get("action"),
        "arguments": decision.get("arguments"),
        "decision_summary": decision.get("decision_summary"),
        "observation": observation,
        "seconds": round(time.perf_counter() - started, 2),
    }


def run_agent(
    goal: str,
    tools: KnowledgeTools,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
    on_step: Callable[[dict], None] = lambda record: None,
) -> AgentState:
    state = AgentState(goal=goal)

    while not state.finished:
        if state.step >= max_steps:
            state.finished = True
            state.stop_reason = "max_steps"
            state.final_answer = f"Агент зупинився: вичерпано ліміт кроків ({max_steps})."
            break

        record = run_step(state, tools, decide, max_steps)
        state.trace.append(record)
        on_step(record)

    return state
