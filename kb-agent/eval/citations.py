"""Checks that every [[citation]] of an answer was received in an observation.

Usage: python -m eval.citations traces/<file>.json [...]
"""

import json
import re
import sys
from pathlib import Path

CITATION = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE = re.compile(r'source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str, observations: list[str]) -> dict:
    cited = CITATION.findall(answer)
    sources = {source for text in observations for source in SOURCE.findall(text)}
    titles = {source.split("#")[0] for source in sources}

    # A citation of a whole note counts when any of its fragments was received.
    invalid = sorted({c for c in cited if c not in sources and c not in titles})

    return {
        "cited": len(cited),
        "invalid": invalid,
        "grounded": bool(cited) and not invalid,
    }


def main() -> None:
    for path in sys.argv[1:]:
        trace = json.loads(Path(path).read_text(encoding="utf-8"))
        observations = [r["observation"] for r in trace["trace"] if r["observation"]]
        result = check_citations(trace["final_answer"], observations)

        print(f"{trace['goal']}\n  {json.dumps(result, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
