"""Citation check v0: flag [n] citations that point at a chunk the model was never sent.

    uv run python -m team_knowledge_assistant.check_citation                 # all eval questions
    uv run python -m team_knowledge_assistant.check_citation --ids q01 q02   # just these

For each eval question: retrieve → gate → build_messages → chat → check the RAW reply → parse_answer.
Each result is written as one JSON line to evals/runs/, so the hand labelling (and Saturday's
faithfulness judge) can reuse the exact replies instead of calling the model again.

Needs Postgres, the embeddings server and the chat model (ANSWER_BACKEND=local).
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from team_knowledge_assistant.answer import (
    CITATION,
    ChatTruncatedError,
    build_messages,
    chat,
    gate,
    parse_answer,
)
from team_knowledge_assistant.Ingest.rerank import RerankedHit
from team_knowledge_assistant.retrieval import retrieve

REPO = Path(__file__).parents[2]
QUESTIONS = REPO / "evals" / "questions.jsonl"
RUNS = REPO / "evals" / "runs"


@dataclass
class CitationCheck:
    cited: list[int]  # every number the reply cites, deduped, in order of first use
    invalid: list[int]  # cited numbers with no source behind them


def check_citations(reply: str, n_sources: int) -> CitationCheck:
    """Find every [n] in `reply` and flag the ones outside 1..n_sources.

    Pure function: no model, no database, so it is easy to unit-test.
    """
    citations = CitationCheck(cited=[], invalid=[])
    for match in CITATION.finditer(reply):
        numbers = [int(s) for s in match.group(1).split(",")]
        for n in numbers:
            if n not in citations.cited:
                citations.cited.append(n)
            if (n < 1 or n > n_sources) and n not in citations.invalid:
                citations.invalid.append(n)
    return citations


def cites_gold(cited: list[int], sent: list[RerankedHit], gold: list[dict]) -> bool | None:
    """True if any valid cited chunk is one of the question's gold sources.

    A gold source is {"file": ..., "heading_path": [...]}; it matches a hit when
    Path(hit.source).name == file and list(hit.heading_path) == heading_path.
    Returns None when there is nothing to compare (no valid citations, or no gold sources).
    """
    valid = [n for n in cited if 1 <= n <= len(sent)]
    if not valid or not gold:
        return None
    for n in valid:
        hit = sent[n - 1]
        for g in gold:
            if Path(hit.source).name == g["file"] and list(hit.heading_path) == g["heading_path"]:
                return True
    return False


def make_record(
    q: dict,
    hits: list[RerankedHit],
    sent: list[RerankedHit],
    *,
    reply: str | None = None,
    check: CitationCheck | None = None,
    found: bool = False,
    not_found_reason: str | None = None,
    answer: str | None = None,
    gold: bool | None = None,
    error: str | None = None,
) -> dict:
    """One result as a JSON-ready dict. Every path builds it here, so every record has the same keys."""
    return {
        "id": q["id"],
        "question": q["question"],
        "match": q["match"],
        "expected": q["answer"],  # the eval set's reference answer, to label claims against
        "scores": [h.score for h in hits],  # all k retrieved, so a gold chunk the gate dropped still shows
        "reply": reply,  # raw model output; None when the model wasn't called or failed
        "sources": [
            {"n": i, "source": h.source, "heading_path": h.heading_path, "content": h.content}
            for i, h in enumerate(sent, 1)
        ],
        "check": asdict(check or CitationCheck(cited=[], invalid=[])),
        "found": found,
        "not_found_reason": not_found_reason,
        "answer": answer,  # what the user would see
        "cites_gold": gold,
        "error": error,
    }


def run_question(q: dict, k: int) -> dict:
    """Answer one eval question and return everything needed to inspect it later, as a dict."""
    hits = retrieve(q["question"], k=k)
    sent = gate(hits)
    if not sent:  # the gate decides "not found"; the model is never called
        return make_record(q, hits, sent, not_found_reason="no_relevant_chunks")
    try:
        reply = chat(build_messages(q["question"], sent))
    except ChatTruncatedError as e:  # one truncated reply shouldn't stop the whole run
        return make_record(q, hits, sent, error=str(e))
    check = check_citations(reply, len(sent))
    answer = parse_answer(reply, sent)
    return make_record(
        q,
        hits,
        sent,
        reply=reply,
        check=check,
        found=answer.found,
        not_found_reason=answer.not_found_reason,
        answer=answer.text,
        gold=cites_gold(check.cited, sent, q["sources"]),
    )


def print_line(record: dict) -> None:
    """One line per question: id, found / not-found reason, cited numbers, invalid numbers, gold."""
    if record["error"]:
        status, reason = "error", "chat_truncated"  # the full message is in the saved record
    else:
        status = "found" if record["found"] else "not_found"
        reason = record["not_found_reason"] or ""
    gold = {True: "gold", False: "not gold", None: ""}[record["cites_gold"]]
    print(
        f"{record['id']:<4}  {status:<9}  {reason:<20}  "
        f"cited {str(record['check']['cited']):<12}  "
        f"invalid {str(record['check']['invalid']):<8}  {gold}"
    )


def print_summary(records: list[dict]) -> None:
    """Totals across the run, split into answerable and not-found questions."""
    answerable = [r for r in records if r["match"] != "none" and not r["error"]]
    unanswerable = [r for r in records if r["match"] == "none" and not r["error"]]
    found = [r for r in records if r["found"]]
    errors = [r for r in records if r["error"]]

    print(f"Questions: {len(records)}")
    print(f"  Answerable, answered:      {sum(r['found'] for r in answerable)}/{len(answerable)}")
    print(f"  Not-found, said not found: {sum(not r['found'] for r in unanswerable)}/{len(unanswerable)}")
    if errors:
        print(f"  Errors (not scored):       {len(errors)} — {', '.join(r['id'] for r in errors)}")

    reasons = Counter(r["not_found_reason"] for r in records if r["not_found_reason"])
    if reasons:
        print("\nNot found, by reason:")
        for reason, n in reasons.most_common():
            print(f"  {reason:<22} {n}")

    with_invalid = [r for r in records if r["check"]["invalid"]]
    print(f"\nReplies with an invalid citation: {len(with_invalid)}", end="")
    print(f" — {', '.join(r['id'] for r in with_invalid)}" if with_invalid else "")

    gold = Counter(r["cites_gold"] for r in found)
    print(f"Found answers citing a gold chunk: {gold[True]}/{len(found)}", end="")
    print(f" (not gold: {gold[False]})" if gold[False] else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--ids", nargs="+", help="only these question ids, e.g. q01 q02")
    parser.add_argument("-k", type=int, default=5, help="chunks retrieved before the not-found gate")
    args = parser.parse_args()

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    if args.ids:
        unknown = set(args.ids) - {q["id"] for q in questions}
        if unknown:
            parser.error(f"no such question ids: {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q["id"] in args.ids]

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"citations-{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    records = []
    with out.open("w") as f:
        for q in questions:
            record = run_question(q, args.k)
            records.append(record)
            f.write(json.dumps(record) + "\n")
            print_line(record)

    print()
    print_summary(records)
    print(f"\nSaved {len(records)} results to {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
