"""Faithfulness judge v0: is each claim supported by the chunks it cites?

    uv run python -m team_knowledge_assistant.judge                 # every graded claim
    uv run python -m team_knowledge_assistant.judge --ids q05       # just these questions

For each claim in evals/claim_labels.yaml whose verdict isn't skip: look up the chunks it cites in
the saved run → ask the chat model for a critique, then pass/fail → compare with the hand label.
Prints TPR (your passes the judge passed) and TNR (your fails the judge failed), then every
disagreement. Each result is written as one JSON line to evals/runs/judge-*.jsonl.

Needs only the chat model (LM Studio). Retrieval is never re-run: the chunks come from the run file.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from team_knowledge_assistant.answer import ChatTruncatedError, chat
from team_knowledge_assistant.config import settings
from team_knowledge_assistant.scripts.show_run import read_jsonl

REPO = Path(__file__).parents[2]
LABELS = REPO / "evals" / "claim_labels.yaml"
RUNS = REPO / "evals" / "runs"
PROMPT_VERSION = "v0"  # bump when SYSTEM_PROMPT changes, so runs stay comparable


# ---------------------------------------------------------------------------------------------
# Part 1: load the claims
# ---------------------------------------------------------------------------------------------


def load_claims(labels_path: Path = LABELS, ids: list[str] | None = None) -> list[dict]:
    """Every claim whose verdict isn't skip, with the chunks it cites attached.

    Returns one dict per claim:
        {"id", "n", "claim", "cited", "label", "verdict", "run", "sources"}
    where "sources" is the list of run sources ({"n", "source", "heading_path", "content"})
    whose "n" is in the claim's "cited", in cited order.
    """
    questions = yaml.safe_load(labels_path.read_text(encoding="utf-8"))
    if ids is not None:
        questions = [q for q in questions if q["id"] in ids]
        unknown_ids = set(ids) - {q["id"] for q in questions}
        if unknown_ids:
            raise ValueError(f"No labels for question ids: {sorted(unknown_ids)}")

    runs: dict[str, dict[str, dict]] = {}  # run file name → {question id → record}, each read once
    claims = []
    for question in questions:
        if question["run"] not in runs:
            run_path = RUNS / question["run"]
            if not run_path.exists():
                raise FileNotFoundError(f"Run file not found: {run_path}")
            runs[question["run"]] = {r["id"]: r for r in read_jsonl(run_path)}
        record = runs[question["run"]][question["id"]]
        sources_by_n = {s["n"]: s for s in record["sources"]}
        for claim in question["claims"]:
            if claim["verdict"] == "skip":
                continue
            sources = []
            for n in claim["cited"]:
                if n not in sources_by_n:
                    raise ValueError(f"Cited source {n} not found in run {question['run']}")
                sources.append(sources_by_n[n])
            claims.append({
                "id": question["id"],
                "n": claim["n"],
                "claim": claim["claim"],
                "cited": claim["cited"],
                "label": claim["label"],
                "verdict": claim["verdict"],
                "run": question["run"],
                "sources": sources,
            })
    return claims


# ---------------------------------------------------------------------------------------------
# Part 2: the prompt
# ---------------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You check whether a claim from an AI-written answer is supported by the sources it cites.

You get numbered sources, then one claim. The claim cites sources by the same numbers, e.g. [2].

Rules:
1. Judge the claim only against the text of the sources. Ignore whether it is true in general:
   a true claim the sources don't state is unsupported.
2. Every part of the claim must be supported. An added detail, qualifier, scope, use case or
   framing that the sources don't state makes the claim unsupported.
3. Paraphrasing is fine. A paraphrase that changes the meaning is not.
4. If one cited source supports the claim, another cited source that is irrelevant doesn't
   matter.

First write a short critique: which parts are supported, by which source, and which part, if
any, is not. Then give the verdict: pass if every part is supported, otherwise fail."""


def format_sources(sources: list[dict]) -> str:
    """Format the sources for the model's prompt.
    Each source is a dict with keys "n", "source", "heading_path", "content".
    """
    return "\n\n".join(
        f"[{s['n']}] {Path(s['source']).name} > {' > '.join(s['heading_path'])}\n{s['content']}"
        for s in sources
    )


def build_judge_messages(claim: str, sources: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{format_sources(sources)}\n\nClaim: {claim}"},
    ]


# ---------------------------------------------------------------------------------------------
# Part 3: call the model and parse the reply
# ---------------------------------------------------------------------------------------------


class Judgment(BaseModel):
    # The reply the model must produce. A comment, not a docstring: Pydantic would copy a docstring
    # into the schema's "description" and send it to the model. Field order matters: the model
    # fills the fields top to bottom, so the critique is written before the verdict.

    model_config = ConfigDict(extra="forbid")  # → "additionalProperties": false in the schema
    critique: str
    verdict: Literal["pass", "fail"]


RESPONSE_FORMAT: dict = {"type": "json_schema",
                         "json_schema": {"name": "judgment", "strict": True,
                                         "schema": Judgment.model_json_schema()}}


def make_result(
    claim: dict,
    *,
    judgment: Judgment | None = None,
    reply: str | None = None,
    error: str | None = None,
) -> dict:
    """One judged claim as a JSON-ready dict. Every path builds it here, so every result has the
    same keys (like check_citation.make_record). judge_verdict and critique are None when the call
    or the parsing failed; error says why."""
    return {
        # copied from the claim
        "id": claim["id"],
        "n": claim["n"],
        "claim": claim["claim"],
        "cited": claim["cited"],
        "label": claim["label"],
        "verdict": claim["verdict"],  # the hand verdict the judge is scored against
        # from the model
        "judge_verdict": judgment.verdict if judgment else None,
        "critique": judgment.critique if judgment else None,
        "reply": reply,  # raw text, kept so a parse failure can be read
        "error": error,
        # so runs with different models or prompts stay comparable
        "model": settings.chat_model,
        "prompt_version": PROMPT_VERSION,
    }


def judge_claim(claim: dict) -> dict:
    """Ask the model about one claim and return a JSON-ready result (see make_result)."""
    messages = build_judge_messages(claim["claim"], claim["sources"])
    try:
        reply = chat(messages, response_format=RESPONSE_FORMAT)
    except ChatTruncatedError as e:  # one cut-off critique shouldn't stop the whole run
        return make_result(claim, error=f"ChatTruncatedError: {e}")
    try:
        judgment = Judgment.model_validate_json(reply)
    except ValidationError as e:
        return make_result(claim, reply=reply, error=f"ValidationError: {e}")
    return make_result(claim, judgment=judgment, reply=reply)


# ---------------------------------------------------------------------------------------------
# Part 4: score
# ---------------------------------------------------------------------------------------------


def score(results: list[dict]) -> dict:
    """Compare judge_verdict with the hand verdict. Pure: no model, easy to unit-test.

    Returns the 2×2 counts and the two rates:
        {"pass_pass", "pass_fail", "fail_pass", "fail_fail",   # <your verdict>_<judge verdict>
         "tpr", "tnr", "errors"}
    tpr = pass_pass / (pass_pass + pass_fail)   your passes the judge also passed
    tnr = fail_fail / (fail_fail + fail_pass)   your fails the judge also failed
    A rate is None when there is nothing to divide by (e.g. --ids picked no fails).
    Results with an error aren't scored, only counted.
    """
    counts = Counter(
        f"{r['verdict']}_{r['judge_verdict']}" for r in results if not r["error"]
    )
    pass_pass, pass_fail = counts["pass_pass"], counts["pass_fail"]
    fail_pass, fail_fail = counts["fail_pass"], counts["fail_fail"]
    return {
        "pass_pass": pass_pass,
        "pass_fail": pass_fail,
        "fail_pass": fail_pass,
        "fail_fail": fail_fail,
        "tpr": rate(pass_pass, pass_pass + pass_fail),
        "tnr": rate(fail_fail, fail_fail + fail_pass),
        "errors": sum(1 for r in results if r["error"]),
    }


def rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def format_rate(hits: int, total: int, value: float | None) -> str:
    """ "11/13  (85%)", or "0/0  (n/a)" when there was nothing to score."""
    count = f"{hits}/{total}"
    return f"{count:<6}({value:.0%})" if value is not None else f"{count:<6}(n/a)"


def first_line(text: str | None, width: int = 110) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= width else line[: width - 1] + "…"


def print_report(results: list[dict], scores: dict) -> None:
    """The two rates with their counts, then every disagreement, then every error."""
    s = scores
    passes, fails = s["pass_pass"] + s["pass_fail"], s["fail_fail"] + s["fail_pass"]
    print(f"Passes kept:   {format_rate(s['pass_pass'], passes, s['tpr'])}   TPR: your passes the judge passed")
    print(f"Fails caught:  {format_rate(s['fail_fail'], fails, s['tnr'])}   TNR: your fails the judge failed")
    if s["errors"]:
        print(f"Errors (not scored): {s['errors']}")

    disagreements = [r for r in results if not r["error"] and r["judge_verdict"] != r["verdict"]]
    print(f"\nDisagreements: {len(disagreements)}")
    for r in disagreements:
        print(f"  {r['id']} c{r['n']}  you={r['verdict']}  judge={r['judge_verdict']}  {first_line(r['critique'])}")

    errors = [r for r in results if r["error"]]
    if errors:
        print("\nErrors:")
        for r in errors:
            print(f"  {r['id']} c{r['n']}  {first_line(r['error'])}")


# ---------------------------------------------------------------------------------------------
# Part 5: run
# ---------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--ids", nargs="+", help="only these question ids, e.g. q05 q26")
    parser.add_argument("--show-replies", action="store_true", help="print each raw model reply")
    args = parser.parse_args()

    try:
        claims = load_claims(args.labels, args.ids)
    except ValueError as e:  # unknown ids, or labels that cite a source the run doesn't have
        parser.error(str(e))

    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"judge-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    print(f"Judging {len(claims)} claims with {settings.chat_model}, prompt {PROMPT_VERSION}\n")

    # Don't tune SYSTEM_PROMPT on this run's disagreements yet: v0's numbers are the baseline.
    results = []
    for claim in claims:
        try:
            result = judge_claim(claim)
        except httpx2.ConnectError:  # nothing listening: every other claim would fail the same way
            sys.exit(
                f"Can't reach the chat model at {settings.chat_base_url}. "
                "Is LM Studio's server running? Start it with: lms server start"
            )
        except httpx2.HTTPStatusError as e:  # e.g. the model isn't loaded, or the request was refused
            sys.exit(f"The chat server answered {e.response.status_code}: {e.response.text[:300]}")
        results.append(result)
        # Appended as it goes, so a crash keeps what's done. The file is only created once the
        # first result is in, so a run that can't reach the model leaves no empty file behind.
        with out.open("a") as f:
            f.write(json.dumps(result) + "\n")
        mark = "ERROR" if result["error"] else ("agree" if result["judge_verdict"] == result["verdict"] else "DISAGREE")
        print(f"{result['id']} c{result['n']}  you={result['verdict']:<4}  judge={result['judge_verdict']!s:<4}  {mark}")
        if args.show_replies:
            print(f"    {result['reply']}\n")

    print()
    print_report(results, score(results))
    print(f"\nSaved {len(results)} results to {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
