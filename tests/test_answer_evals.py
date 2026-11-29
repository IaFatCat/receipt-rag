"""Step 4 tests: scorers, LLM judge / faithfulness against a fake OpenRouter, LLM cache replay, label sheet,
judge calibration and CI thresholds. No money is spent."""

from __future__ import annotations

import asyncio
import csv
import json
from collections import Counter

import httpx
import pytest
import tenacity

from conftest import ROOT, run_main
from rag.answer import AnswerResult, Citation, Claim
from rag.evals.answers import (TestItem, aggregate, answer_text, calibrate, check_thresholds, cohen_kappa,
                               deterministic, evaluate_answers, fact_present, faithfulness, load_testset,
                               update_label_sheet)
from rag.llm import CostMeter, LLMCache, LLMError, OpenRouterClient

TestItem.__test__ = False          # not a pytest class despite the name


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(OpenRouterClient._post.retry, "wait", tenacity.wait_none())


def item(**kw) -> TestItem:
    base = dict(id="x1", category="factual", question="Ліміт на готель?", answerable=True,
                expected_answer="2000 грн за ніч", key_facts=["2000"], expected_sources=["pol_2025"])
    return TestItem(**{**base, **kw})


def result(status="answered", text="Ліміт — 2000 грн за ніч.", doc="pol_2025") -> AnswerResult:
    r = AnswerResult(question="q", status=status)
    if status == "answered":
        r.claims = [Claim(text=text, sources=["S1"])]
        r.citations = {"S1": Citation("S1", f"{doc}#0", doc, "Положення", "Положення › 2. Ліміти")}
        r.context = [{"sid": "S1", "chunk_id": f"{doc}#0", "doc_id": doc, "section": "2. Ліміти",
                      "text": "Проживання — не більше 2000 грн за ніч.", "rerank": 0.9}]
    else:
        r.missing = "немає даних"
    return r


# ---------------------------------------------------------------- deterministic scorers

def test_fact_matching():
    assert fact_present("2000", "ліміт 2 000 грн")                       # thousands separator
    assert fact_present(["3 роки", "трьох років"], "Протягом ТРЬОХ років")
    assert not fact_present("ні", "фіскальні чеки приймаються")          # short word only as a whole word
    assert fact_present("ні", "Ні, слип не замінює чек")
    assert fact_present("п'ятого банківського дня", "до п’ятого банківського дня")   # typographic apostrophe


def test_deterministic_scores():
    d = deterministic(item(forbidden_facts=["1500"]), result(text="Ліміт 2000 грн, раніше було 1500 грн."))
    assert d["abstention_correct"] and d["key_facts_found"] == 1 and d["forbidden_found"] == ["1500"]
    assert d["source_hit"] is True and d["cited_docs"] == ["pol_2025"]
    wrong_doc = deterministic(item(), result(doc="pol_2024"))
    assert wrong_doc["source_hit"] is False
    refused = deterministic(item(), result("not_in_corpus"))
    assert not refused["abstention_correct"] and refused["key_facts_found"] == 0
    ok_refusal = deterministic(item(answerable=False, key_facts=[], expected_sources=[]), result("not_in_corpus"))
    assert ok_refusal["abstention_correct"] and ok_refusal["source_hit"] is None
    assert answer_text(result("not_in_corpus")).startswith("У документах цього немає.")


def row(id_, answerable, answered, judge="pass", facts=(1, 1), forbidden=(), source_hit=True, faith=("supported",)):
    return {"id": id_, "category": "factual" if answerable else "no_answer", "answerable": answerable,
            "answered": answered, "status": "answered" if answered else "not_in_corpus", "abstention_correct": answered == answerable, "verified": False,
            "key_facts_found": facts[0], "key_facts_total": facts[1], "forbidden_found": list(forbidden),
            "source_hit": source_hit if answerable else None, "judge": judge, "judge_reason": "r",
            "faithfulness": [{"claim_index": i, "verdict": v, "reason": ""} for i, v in enumerate(faith)],
            "gen_cost_usd": 0.0003, "eval_cost_usd": 0.0002, "latency_s": 2.0, "top_score": 0.9 if answerable else 0.05,
            "gate": "" if answered else "retrieval", "answer_hash": f"h{id_}", "answer": "a", "question": "q",
            "expected_answer": "e", "model": "m", "prompt_version": "v1", "judge_prompt": "judge_v1", "judge_model": "j"}


def test_aggregate_and_thresholds(tmp_path):
    rows = [row("a", True, True), row("b", True, False, judge="fail", facts=(0, 2), faith=()),
            row("c", False, False, faith=()), row("d", False, True, judge="fail", forbidden=["8000"], faith=("not_supported",))]
    m = aggregate(rows)
    assert m["abstention_acc"] == 0.5 and m["false_answer_rate"] == 0.5 and m["missed_answer_rate"] == 0.5
    assert m["key_facts_recall"] == pytest.approx(1 / 3, abs=1e-3) and m["forbidden_rate"] == 0.25
    assert m["faithfulness"] == 0.5 and m["judge_pass"] == 0.5
    assert m["gen_cost_per_1000_usd"] == pytest.approx(0.3) and m["eval_cost_per_1000_usd"] == pytest.approx(0.2)
    assert m["gate"]["answerable_min_top"] == 0.9 and m["gate"]["unanswerable_max_top"] == 0.05
    th = tmp_path / "t.yaml"
    th.write_text("judge_pass: 0.4\nfalse_answer_rate: 0.2\nno_such_metric: 1\n", encoding="utf-8")
    failures = check_thresholds(m, th)
    assert failures == ["false_answer_rate = 0.5 > max 0.2", "no_such_metric: metric missing"]


# ---------------------------------------------------------------- label sheet and calibration

def read_sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f, delimiter=";")}


def test_label_sheet_keeps_labels_until_the_answer_changes(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [row("a", True, True), row("b", True, True)]
    update_label_sheet(rows, path)
    sheet = read_sheet(path)
    assert set(sheet) == {"a", "b"} and "judge" not in sheet["a"]              # blind labelling: no judge verdict
    sheet["a"]["human_verdict"], sheet["b"]["human_verdict"] = "так", "ні"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet["a"]), delimiter=";")
        w.writeheader()
        w.writerows(sheet.values())
    rows[1]["answer_hash"] = "changed"
    update_label_sheet(rows, path)
    sheet = read_sheet(path)
    assert sheet["a"]["human_verdict"] == "так"
    assert sheet["b"]["human_verdict"] == "" and "заново" in sheet["b"]["human_note"]
    update_label_sheet([row("c", False, False)], path)                       # partial run keeps the other rows
    assert set(read_sheet(path)) == {"a", "b", "c"}


def test_calibration(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [row(str(i), True, True, judge=j) for i, j in enumerate(["pass", "pass", "fail", "fail", "pass"])]
    update_label_sheet(rows, path)
    sheet = read_sheet(path)
    for id_, v in zip(sheet, ["так", "pass", "ні", "так", ""]):              # last one is not labelled
        sheet[id_]["human_verdict"] = v
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet["0"]), delimiter=";")
        w.writeheader()
        w.writerows(sheet.values())
    c = calibrate(rows, path)
    assert c["labeled"] == 4 and c["agreement"] == 0.75
    assert c["confusion"] == {"human_pass_judge_pass": 2, "human_pass_judge_fail": 1,
                              "human_fail_judge_pass": 0, "human_fail_judge_fail": 1}
    assert [d["id"] for d in c["disagreements"]] == ["3"]
    assert cohen_kappa([True, True, False, True], [True, True, False, False]) == 0.5
    assert cohen_kappa([True, False], [True, False]) == 1.0


def test_calibrate_command(tmp_path):
    evals = tmp_path / "evals"
    (evals / "results").mkdir(parents=True)
    rows = [row(str(i), True, True, judge="pass" if i % 3 else "fail") for i in range(11)]
    with (evals / "results" / "answers.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    update_label_sheet(rows, evals / "human_labels.csv")
    sheet = read_sheet(evals / "human_labels.csv")
    for r in rows:
        sheet[r["id"]]["human_verdict"] = "так" if r["judge"] == "pass" else "ні"
    with (evals / "human_labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet["0"]), delimiter=";")
        w.writeheader()
        w.writerows(sheet.values())
    proc = run_main(tmp_path / "data", evals, "calibrate-judge")
    assert "Згода: **100%**" in proc.stdout and "κ = **1.0**" in proc.stdout
    assert (evals / "results" / "judge_calibration_judge_v1.md").exists() and (evals / "results" / "answers.md").exists()


# ---------------------------------------------------------------- LLM scorers against a fake OpenRouter

def fake_openrouter(replies: dict[str, list], seen: list) -> httpx.MockTransport:
    """Replies by schema name: RAGAnswer / Judgement / Faithfulness each take the next JSON from their list."""
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        name = payload["response_format"]["json_schema"]["name"]
        seen.append(name)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(replies[name].pop(0), ensure_ascii=False)}}],
                                         "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cost": 0.0001}})
    return httpx.MockTransport(handler)


def test_faithfulness_needs_one_verdict_per_claim():
    seen = []
    r = result()
    r.claims.append(Claim(text="Таксі не відшкодовується.", sources=["S1"]))
    short = {"verdicts": [{"claim_index": 0, "verdict": "supported", "reason": ""}]}
    full = {"verdicts": [{"claim_index": 1, "verdict": "not_supported", "reason": "про таксі в джерелі нічого"},
                         {"claim_index": 0, "verdict": "supported", "reason": ""}]}
    llm = OpenRouterClient(CostMeter(), transport=fake_openrouter({"Faithfulness": [short, full]}, seen))
    verdicts = asyncio.run(faithfulness(r, llm))
    assert seen == ["Faithfulness", "Faithfulness"]                     # the miscount went back to the model
    assert [v.verdict for v in verdicts] == ["supported", "not_supported"]
    assert asyncio.run(faithfulness(result("not_in_corpus"), llm)) == []   # nothing to check, no call


def test_evaluate_answers_end_to_end_and_cache_replay(retriever, tmp_path):
    items = [item(id="t1", as_of="2025-09-01", key_facts=["2000"], forbidden_facts=["1500"], expected_sources=[]),
             item(id="t2", category="no_answer", question="Яка погода буде в Карпатах у суботу?", answerable=False,
                  key_facts=[], expected_sources=[], expected_answer="У документах цього немає.")]
    replies = {"RAGAnswer": [{"status": "answered", "missing": "",
                              "claims": [{"text": "Ліміт — 2000 грн за ніч.", "sources": ["S1"]}]}],
               "Judgement": [{"verdict": "pass", "reason": "збігається"}, {"verdict": "pass", "reason": "відмова"}],
               "Faithfulness": [{"verdicts": [{"claim_index": 0, "verdict": "supported", "reason": ""}]}]}
    seen = []
    cache = LLMCache(tmp_path / "llm.json")
    llm = OpenRouterClient(CostMeter(), transport=fake_openrouter(replies, seen), cache=cache)
    rows = asyncio.run(evaluate_answers(items, retriever, llm, llm, log=lambda *_: None))
    cache.save()
    # t2 stops at the retrieval gate: only the judge is called for it
    assert Counter(seen) == {"RAGAnswer": 1, "Judgement": 2, "Faithfulness": 1}
    t1, t2 = rows
    assert t1["answered"] and t1["key_facts_found"] == 1 and t1["faithfulness"][0]["verdict"] == "supported"
    assert t2["gate"] == "retrieval" and t2["abstention_correct"]
    assert t1["gen_cost_usd"] == pytest.approx(0.0001) and t1["eval_cost_usd"] == pytest.approx(0.0002)

    # CI: no key, no network — every call is replayed from the committed cache, costs are still reported
    replay = OpenRouterClient(CostMeter(), api_key="", cache=LLMCache(tmp_path / "llm.json"))
    again = asyncio.run(evaluate_answers(items, retriever, replay, replay, log=lambda *_: None))
    assert [r["answer_hash"] for r in again] == [r["answer_hash"] for r in rows]
    assert replay.meter.calls == 0 and replay.meter.cache_hits == 4 and replay.meter.cost_usd == 0
    assert replay.meter.list_cost_usd == pytest.approx(0.0004)

    # a question that is not in the cache fails loudly instead of silently scoring nothing
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        asyncio.run(evaluate_answers([item(id="t3", as_of="2025-09-01", question="Ліміт на готель за ніч у 2025?")],
                                     retriever, replay, replay, log=lambda *_: None))


def test_judge_prompts_render():
    from rag.answer import load_prompt_file
    for name in ("judge_v1", "judge_v2", "faithfulness_v1"):
        p = load_prompt_file(name)
        assert p["system"] and p["user"]
        p["user"].format_map({"question": "q", "expected": "e", "answer": "a", "as_of": "2025-09-01", "claims": "c"})
    assert "{as_of}" in load_prompt_file("judge_v2")["user"]


# ---------------------------------------------------------------- the real test set

def test_project_testset_is_valid():
    items = load_testset(ROOT / "evals" / "testset.yaml")
    cats = Counter(i.category for i in items)
    assert len(items) >= 20 and cats["no_answer"] >= 5 and cats["trap_similar"] and cats["trap_outdated"]
    for i in items:
        assert i.answerable == bool(i.key_facts), f"{i.id}: answerable questions need key facts, others none"
        assert not i.answerable or i.expected_sources, f"{i.id}: no expected sources"


def test_label_sheet_saved_by_excel_with_tabs(tmp_path):
    """Excel may save the sheet tab-separated: labels must still be read, and the next run restores ';'."""
    path = tmp_path / "labels.csv"
    rows = [row("a", True, True), row("b", True, True, judge="fail")]
    update_label_sheet(rows, path)
    sheet = read_sheet(path)
    sheet["a"]["human_verdict"], sheet["b"]["human_verdict"] = "так", "ні"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet["a"]), delimiter="\t")
        w.writeheader()
        w.writerows(sheet.values())
    assert calibrate(rows, path)["agreement"] == 1.0
    update_label_sheet(rows, path)
    assert ";" in path.read_text(encoding="utf-8-sig").split("\n", 1)[0]
    assert read_sheet(path)["b"]["human_verdict"] == "ні"
