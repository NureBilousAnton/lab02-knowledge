import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.validator import validate_decision
from eval.citations import check_citations
from kb.tools import KnowledgeTools


def scripted(*decisions):
    queue = iter(decisions)

    return lambda goal, observations, step, max_steps: next(queue)


def act(action, **arguments):
    return {"action": action, "arguments": arguments}


def test_threshold_gives_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, top_k=4, max_distance=0.01)

    assert strict.search_knowledge("рецепт борщу").startswith("NOT_FOUND")


def test_search_read_finish(tools):
    decide = scripted(
        act("search_knowledge", query="абревіатури та скорочення в назвах"),
        act("read_note", path="Рефакторинг/Rename.md"),
        act("finish", answer="Однобуквені назви [[Rename]]"),
    )
    state = run_agent("Які назви змінити?", tools, decide)

    assert state.stop_reason == "finish"
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith('<note source="[[Rename]]"')


def test_path_outside_the_vault_becomes_observation(tools):
    decide = scripted(act("read_note", path="../../.env"), act("finish", answer="ok"))

    assert run_agent("Тест", tools, decide).observations[0].startswith("ERROR: path outside")


@pytest.mark.parametrize(
    "decision",
    [act("delete_note", path="a"), act("search_knowledge", tag="a"), act("finish", answer=1)],
)
def test_invalid_decision(decision):
    with pytest.raises(DecisionError):
        validate_decision(decision)


def test_repeated_search_is_rejected_and_loop_stops(tools):
    state = run_agent("Цикл", tools, lambda *_: act("search_knowledge", query="код"), max_steps=3)

    assert (state.stop_reason, state.step) == ("max_steps", 3)
    assert state.observations[1].startswith("ERROR: this action was already done")


def test_invented_citation_is_found():
    observations = ['<fragment source="[[Rename#Приклад]]">...']

    assert check_citations("Так [[Rename#Приклад]]", observations)["grounded"]
    assert check_citations("Так [[Kubernetes]]", observations)["invalid"] == ["Kubernetes"]
