"""Write a Markdown page for reading a citation-check run: each reply next to the chunks it was sent.

    uv run python -m team_knowledge_assistant.scripts.show_run                     # latest run
    uv run python -m team_knowledge_assistant.scripts.show_run --ids q13 q14       # just these
    uv run python -m team_knowledge_assistant.scripts.show_run --run citations-20261128-162157.jsonl

For each question: the question, the expected answer, the gold sources, the outcome and the model's
raw reply. Then every chunk the model was sent, with its reranker score and two marks: whether the
reply cites it, and whether it is a gold chunk. Use it to judge, chunk by chunk, whether the model
used what it was given. Open the page in VS Code's Markdown preview (Ctrl+Shift+V).

Reads a run from evals/runs/ (written by check_citation) and evals/questions.jsonl for the gold
sources. Needs no database or model.
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).parents[3]
QUESTIONS = REPO / "evals" / "questions.jsonl"
RUNS = REPO / "evals" / "runs"
OUT = REPO / "notes" / "run-review.md"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def quote(text: str) -> str:
    """Markdown blockquote, so a chunk's own headings and code blocks still render inside it."""
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def is_gold(source: dict, gold: list[dict]) -> bool:
    """Same match as check_citation.cites_gold: file name plus exact heading path."""
    return any(
        Path(source["source"]).name == g["file"] and source["heading_path"] == g["heading_path"]
        for g in gold
    )


def outcome(record: dict) -> str:
    if record["error"]:
        return f"error: {record['error']}"
    if record["found"]:
        return "answered"
    return f"not found ({record['not_found_reason']})"


def render(records: list[dict], gold_by_id: dict[str, list[dict]], run: str) -> str:
    out = [f"# Run review: `{run}`\n"]
    for r in records:
        gold = gold_by_id.get(r["id"], [])
        cited = set(r["check"]["cited"])
        scores = ", ".join(f"{s:.2f}" for s in r["scores"])
        gold_list = "; ".join(f"{g['file']} > {' > '.join(g['heading_path'])}" for g in gold) or "none"

        out += [
            f"---\n\n## {r['id']}: {r['question']}\n",
            f"**Expected:** {r['expected']}  \n**Gold:** {gold_list}\n",
            f"**Outcome:** {outcome(r)} · sent {len(r['sources'])} of {len(r['scores'])} "
            f"· top-{len(r['scores'])} scores: {scores} (gate −1.5)",
        ]
        if r["check"]["invalid"]:
            out.append(f"**Invalid citations:** {r['check']['invalid']}")
        out.append(f"\n**Model's reply:**\n\n{quote(r['reply']) if r['reply'] else '> (model not called)'}\n")

        if r["sources"]:
            out.append("### Chunks sent\n")
        for s in r["sources"]:
            marks = ["cited" if s["n"] in cited else "**not cited**"]
            if is_gold(s, gold):
                marks.append("**gold**")
            heading = " > ".join(s["heading_path"])
            out.append(
                f"#### [{s['n']}] {heading}\n\n"
                f"`{Path(s['source']).name}` · score {r['scores'][s['n'] - 1]:.2f} · {' · '.join(marks)}\n\n"
                f"{quote(s['content'])}\n"
            )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="file name in evals/runs/; default: the latest citations run")
    parser.add_argument("--ids", nargs="+", help="only these question ids, e.g. q13 q14")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    runs = sorted(RUNS.glob("citations-*.jsonl"))
    if not args.run and not runs:
        parser.error(f"no runs in {RUNS.relative_to(REPO)}; run check_citation first")
    run = RUNS / args.run if args.run else runs[-1]

    records = read_jsonl(run)
    if args.ids:
        unknown = set(args.ids) - {r["id"] for r in records}
        if unknown:
            parser.error(f"not in this run: {', '.join(sorted(unknown))}")
        records = [r for r in records if r["id"] in args.ids]

    gold_by_id = {q["id"]: q["sources"] for q in read_jsonl(QUESTIONS)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(records, gold_by_id, run.name))
    print(f"Wrote {len(records)} questions from {run.name} to {args.out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
