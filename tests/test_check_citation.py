import pytest

from team_knowledge_assistant import check_citation
from team_knowledge_assistant.answer import ChatTruncatedError
from team_knowledge_assistant.check_citation import CitationCheck, check_citations, cites_gold, run_question
from team_knowledge_assistant.Ingest.rerank import RerankedHit


def hit(id_, score=1.0):
    return RerankedHit(id_, f"data/docs/Doc {id_}.md", ["Doc", f"Section {id_}"], "text", score, id_)


def gold(id_):
    return {"file": f"Doc {id_}.md", "heading_path": ["Doc", f"Section {id_}"]}


@pytest.mark.parametrize(
    ("reply", "n_sources", "cited", "invalid"),
    [
        ("A [1]. B [2].", 3, [1, 2], []),
        ("A [1, 3].", 2, [1, 3], [3]),  # the case the check exists for: a source that wasn't sent
        ("A [2]. B [2][1].", 3, [2, 1], []),  # deduped, in order of first use
        ("A [0].", 3, [0], [0]),
        ("A [3]. B [3].", 2, [3], [3]),
        ("A [0]. B [0]. C [0].", 3, [0], [0]),  # an invalid number repeated is listed once
        ("A [4][0][4]. B [1].", 2, [4, 0, 1], [4, 0]),
        ("NOT_FOUND", 3, [], []),
        ("A [1].", 0, [1], [1]),  # nothing was sent, so every citation is invalid
    ],
)
def test_check_citations(reply, n_sources, cited, invalid):
    assert check_citations(reply, n_sources) == CitationCheck(cited, invalid)


SENT = [hit(1), hit(2), hit(3)]


@pytest.mark.parametrize(
    ("cited", "sent", "gold_sources", "expected"),
    [
        ([2], SENT, [gold(2)], True),
        ([1], SENT, [gold(2)], False),
        ([1, 3], SENT, [gold(9)], False),
        ([], SENT, [gold(2)], None),  # no citations: nothing to compare
        ([7], SENT, [gold(2)], None),  # only an invalid citation
        ([1], SENT, [], None),  # a not-found question has no gold
        ([0, 2], SENT, [gold(2)], True),  # [0] must not wrap round to the last chunk
        ([2], SENT, [gold(9), gold(2)], True),  # any gold source counts
        ([2], SENT, [{"file": "Doc 2.md", "heading_path": ["Doc", "Section 1"]}], False),  # right file, wrong section
        ([1], [], [gold(1)], None),
    ],
)
def test_cites_gold(cited, sent, gold_sources, expected):
    assert cites_gold(cited, sent, gold_sources) is expected


QUESTION = {"id": "q01", "question": "x?", "answer": "ref", "match": "any", "sources": [gold(1)]}


@pytest.fixture
def pipeline(monkeypatch):
    """Fake retrieval and the model: `install(hits, reply)`; a reply that is an exception is raised."""

    def install(hits, reply="unused"):
        monkeypatch.setattr(check_citation, "retrieve", lambda question, k: hits)

        def chat(messages):
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(check_citation, "chat", chat)

    return install


def test_run_question_checks_the_raw_reply(pipeline):
    pipeline([hit(1, 3.0), hit(2, -5.0)], "Default None [1][7].")  # hit 2 is below the gate
    r = run_question(QUESTION, k=5)
    assert r["check"] == {"cited": [1, 7], "invalid": [7]}
    assert r["answer"] == "Default None [1]."  # parse_answer removed the [7] the check caught
    assert r["found"] is True
    assert r["cites_gold"] is True
    assert [s["n"] for s in r["sources"]] == [1]
    assert r["scores"] == [3.0, -5.0]


def test_run_question_gate_miss_never_calls_the_model(pipeline):
    pipeline([hit(1, -5.0)], RuntimeError("the model must not be called"))
    r = run_question(QUESTION, k=5)
    assert r["not_found_reason"] == "no_relevant_chunks"
    assert r["reply"] is None
    assert r["sources"] == []


def test_run_question_records_a_truncated_reply(pipeline):
    pipeline([hit(1, 3.0)], ChatTruncatedError("stopped at max_tokens=1024"))
    r = run_question(QUESTION, k=5)
    assert r["error"] == "stopped at max_tokens=1024"
    assert r["found"] is False


def test_every_path_has_the_same_keys(pipeline):
    keys = []
    for hits, reply in [
        ([hit(1, 3.0)], "Answer [1]."),
        ([hit(1, 3.0)], "NOT_FOUND"),
        ([hit(1, -5.0)], "unused"),
        ([hit(1, 3.0)], ChatTruncatedError("cut off")),
    ]:
        pipeline(hits, reply)
        keys.append(set(run_question(QUESTION, k=5)))
    assert all(k == keys[0] for k in keys)
