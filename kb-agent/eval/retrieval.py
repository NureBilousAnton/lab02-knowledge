"""Search quality on retrieval_set.json: hit@k, MRR and distances for the threshold."""

import json
from pathlib import Path

from kb.store import KnowledgeStore
from kb.tools import build_tools

HERE = Path(__file__).parent


def evaluate(store: KnowledgeStore, cases: list[dict], k: int, max_distance: float) -> dict:
    rows = []
    for case in cases:
        hits = store.search(case["query"], k)
        ranks = [i for i, hit in enumerate(hits, 1) if hit.path in case["expected"]]
        rows.append(
            {
                "query": case["query"],
                "in_scope": bool(case["expected"]),
                "rank": ranks[0] if ranks else None,
                # For an in-scope query the threshold has to let the right note through.
                "distance": round(hits[ranks[0] - 1 if ranks else 0].distance, 3),
            }
        )

    ranks = [row["rank"] for row in rows if row["in_scope"]]
    accepted = [row for row in rows if not row["in_scope"] and row["distance"] <= max_distance]

    return {
        "k": k,
        "hit_at_k": round(sum(rank is not None for rank in ranks) / len(ranks), 3),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 3),
        "max_distance": max_distance,
        "false_accepts": len(accepted),
        "rows": rows,
    }


def main() -> None:
    tools = build_tools()
    cases = json.loads((HERE / "retrieval_set.json").read_text(encoding="utf-8"))
    report = evaluate(tools.store, cases, tools.top_k, tools.max_distance)

    for row in report["rows"]:
        print(f"{row['rank'] or '-'}  {row['distance']:.3f}  {row['query']}")
    print(
        f"hit@{report['k']} = {report['hit_at_k']}, MRR = {report['mrr']}, "
        f"false accepts at {report['max_distance']}: {report['false_accepts']}"
    )

    path = HERE / "retrieval_results.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
