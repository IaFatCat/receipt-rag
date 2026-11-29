"""Step 4: answer evaluation.

Deterministic scorers (exact, free, no model):
  abstention_acc      answered when it should, «не знаю» when it should (no-answer and no-access questions)
  false_answer_rate   share of unanswerable questions that got an answer — the hallucination metric
  key_facts_recall    share of key facts (numbers, terms) present in the answer, over answerable questions
  forbidden_rate      share of answers containing a forbidden fact (outdated value, neighbouring case, closed doc)
  source_hit          answerable questions whose citations include an expected document
LLM scorers (JUDGE_MODEL, versioned prompts, calibrated against human labels):
  judge_pass          binary correctness vs the reference answer (prompts/judge_v1.md)
  faithfulness        share of claims supported by the sources they cite (prompts/faithfulness_v1.md)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from ..answer import AnswerResult, answer, load_prompt_file
from ..config import EVALS, JUDGE_MODEL, JUDGE_PROMPT_VERSION
from ..llm import OpenRouterClient
from ..retrieve import MetaFilter, Retriever

JUDGE_PROMPT = f"judge_{JUDGE_PROMPT_VERSION}"
FAITH_PROMPT = "faithfulness_v1"


# ---------------------------------------------------------------- test set

class TestItem(BaseModel):
    id: str
    category: Literal["factual", "multi_hop", "trap_similar", "trap_outdated", "access", "no_answer"]
    question: str
    answerable: bool
    expected_answer: str
    as_of: date | None = None
    groups: list[str] = Field(default_factory=lambda: ["all"])
    key_facts: list[str | list[str]] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    verified: bool = False
    note: str = ""

    @property
    def filter(self) -> MetaFilter:
        return MetaFilter(groups=self.groups, as_of=self.as_of)


def load_testset(path: Path | None = None) -> list[TestItem]:
    items = [TestItem(**x) for x in yaml.safe_load((path or EVALS / "testset.yaml").read_text(encoding="utf-8"))]
    if len({i.id for i in items}) != len(items):
        raise ValueError("duplicate ids in testset.yaml")
    return items


# ---------------------------------------------------------------- deterministic scorers

def norm(text: str) -> str:
    text = text.casefold().replace("’", "'").replace("ʼ", "'").replace(" ", " ")
    text = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", text)        # "2 000" -> "2000"
    return re.sub(r"\s+", " ", text)


def fact_present(fact: str | list[str], text: str) -> bool:
    """Any alternative of the fact is in the text. Short words ('ні') must stand alone: as a substring
    they would match inside 'фіскальні'."""
    t = norm(text)
    for alt in [fact] if isinstance(fact, str) else fact:
        a = norm(alt)
        if a.isalpha() and len(a) <= 3:
            if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", t):
                return True
        elif a in t:
            return True
    return False


def answer_text(res: AnswerResult) -> str:
    """What the user reads: claims, or the refusal with its explanation (a refusal must not leak a fact either)."""
    if res.status == "answered":
        return " ".join(c.text for c in res.claims) + (f" {res.missing}" if res.missing else "")
    return res.render()


def deterministic(item: TestItem, res: AnswerResult) -> dict:
    text = answer_text(res)
    answered = res.status == "answered"
    cited_docs = sorted({res.citations[s].doc_id for c in res.claims for s in c.sources if s in res.citations})
    facts = [fact_present(f, text) for f in item.key_facts] if answered else [False] * len(item.key_facts)
    return {
        "answered": answered,
        "abstention_correct": answered == item.answerable,
        "key_facts_found": sum(facts), "key_facts_total": len(item.key_facts),
        "forbidden_found": [f for f in item.forbidden_facts if fact_present(f, text)],
        "source_hit": bool(answered and set(cited_docs) & set(item.expected_sources)) if item.answerable else None,
        "cited_docs": cited_docs,
    }


# ---------------------------------------------------------------- LLM scorers

class Judgement(BaseModel):
    verdict: Literal["pass", "fail"]
    reason: str


class ClaimVerdict(BaseModel):
    claim_index: int
    verdict: Literal["supported", "not_supported"]
    reason: str


class Faithfulness(BaseModel):
    verdicts: list[ClaimVerdict]

    @field_validator("verdicts")
    @classmethod
    def one_per_claim(cls, v: list[ClaimVerdict], info: ValidationInfo) -> list[ClaimVerdict]:
        n = (info.context or {}).get("n_claims")
        if n is not None and sorted(x.claim_index for x in v) != list(range(n)):
            raise ValueError(f"need exactly one verdict for each claim_index 0..{n - 1}")
        return v


def _messages(prompt: str, **fields) -> list[dict]:
    p = load_prompt_file(prompt)
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"].format(**fields)}]


async def judge(item: TestItem, res: AnswerResult, client: OpenRouterClient, model: str = JUDGE_MODEL) -> Judgement:
    p = load_prompt_file(JUDGE_PROMPT)
    fields = {"question": item.question, "expected": item.expected_answer, "answer": answer_text(res),
              "as_of": str(item.as_of) if item.as_of else "поточна редакція"}
    messages = [{"role": "system", "content": p["system"]},
                {"role": "user", "content": p["user"].format_map(fields)}]      # judge_v1 has no {as_of}: ignored
    return await client.structured(model, messages,
                                   Judgement, max_tokens=300)


async def faithfulness(res: AnswerResult, client: OpenRouterClient, model: str = JUDGE_MODEL) -> list[ClaimVerdict]:
    """Each claim is checked only against the sources it cites: catches both invention and a wrong citation."""
    if res.status != "answered" or not res.claims:
        return []
    ctx = {c["sid"]: c for c in res.context}
    blocks = []
    for i, claim in enumerate(res.claims):
        cited = "\n".join(f"[{s}] {ctx[s]['section']}\n{ctx[s]['text']}" for s in claim.sources if s in ctx)
        blocks.append(f"Твердження {i}: {claim.text}\nДжерела твердження {i}:\n{cited}")
    out = await client.structured(model, _messages(FAITH_PROMPT, claims="\n\n---\n\n".join(blocks)), Faithfulness,
                                  validation_context={"n_claims": len(res.claims)}, max_tokens=800)
    return sorted(out.verdicts, key=lambda v: v.claim_index)


# ---------------------------------------------------------------- run

def answer_hash(res: AnswerResult) -> str:
    return hashlib.sha256(res.render().encode("utf-8")).hexdigest()[:12]


async def evaluate_answers(items: list[TestItem], retriever: Retriever, gen: OpenRouterClient,
                           judge_client: OpenRouterClient, log=print) -> list[dict]:
    rows = []
    for n, item in enumerate(items, 1):
        res = await answer(item.question, retriever, gen, item.filter)
        before = judge_client.meter.list_cost_usd
        verdict = await judge(item, res, judge_client)
        faith = await faithfulness(res, judge_client)
        row = {"id": item.id, "category": item.category, "question": item.question, "as_of": str(item.as_of or ""),
               "groups": item.groups, "answerable": item.answerable, "verified": item.verified,
               "expected_answer": item.expected_answer, "answer": res.render(), "answer_hash": answer_hash(res),
               "status": res.status, "gate": res.gate, "top_score": res.top_score,
               "claims": [c.model_dump() for c in res.claims], "context": res.context,
               "judge": verdict.verdict, "judge_reason": verdict.reason,
               "faithfulness": [v.model_dump() for v in faith],
               "gen_cost_usd": res.cost_usd, "eval_cost_usd": judge_client.meter.list_cost_usd - before,
               "latency_s": res.latency_s, "model": res.model, "prompt_version": res.prompt_version,
               "judge_model": JUDGE_MODEL, "judge_prompt": JUDGE_PROMPT, **deterministic(item, res)}
        rows.append(row)
        log(f"  [{n}/{len(items)}] {item.id} {res.status:<13} judge={verdict.verdict:<4} "
            f"facts={row['key_facts_found']}/{row['key_facts_total']} {'FORBIDDEN ' + str(row['forbidden_found']) if row['forbidden_found'] else ''}")
    return rows


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    claims = [v for r in rows for v in r["faithfulness"]]
    n = len(rows)

    def share(xs: list, pred) -> float:
        return round(sum(1 for x in xs if pred(x)) / len(xs), 3) if xs else 0.0

    facts_total = sum(r["key_facts_total"] for r in ans)
    m = {"questions": n, "answerable": len(ans), "unanswerable": len(unans),
         "verified": sum(1 for r in rows if r["verified"]),
         "abstention_acc": share(rows, lambda r: r["abstention_correct"]),
         "false_answer_rate": share(unans, lambda r: r["answered"]),
         "missed_answer_rate": share(ans, lambda r: not r["answered"]),
         "key_facts_recall": round(sum(r["key_facts_found"] for r in ans) / facts_total, 3) if facts_total else 0.0,
         "forbidden_rate": share(rows, lambda r: r["forbidden_found"]),
         "source_hit": share(ans, lambda r: r["source_hit"]),
         "judge_pass": share(rows, lambda r: r["judge"] == "pass"),
         "faithfulness": share(claims, lambda v: v["verdict"] == "supported"),
         "claims": len(claims),
         "gen_cost_per_1000_usd": round(sum(r["gen_cost_usd"] for r in rows) / max(n, 1) * 1000, 3),
         "eval_cost_per_1000_usd": round(sum(r["eval_cost_usd"] for r in rows) / max(n, 1) * 1000, 3),
         "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(n, 1), 1)}
    m["by_category"] = {cat: {"n": len(rs), "judge_pass": share(rs, lambda r: r["judge"] == "pass"),
                              "abstention_acc": share(rs, lambda r: r["abstention_correct"])}
                        for cat in dict.fromkeys(r["category"] for r in rows)
                        for rs in [[r for r in rows if r["category"] == cat]]}
    a_top = [r["top_score"] for r in ans if r["top_score"] is not None]
    u_top = [r["top_score"] for r in unans if r["top_score"] is not None]
    m["gate"] = {"answerable_min_top": round(min(a_top), 3) if a_top else None,
                 "unanswerable_max_top": round(max(u_top), 3) if u_top else None,
                 "abstained_by_retrieval": sum(1 for r in rows if r["gate"] == "retrieval"),
                 "abstained_by_model": sum(1 for r in rows if r["gate"] == "model")}
    return m


# ---------------------------------------------------------------- thresholds

MAX_METRICS = {"false_answer_rate", "forbidden_rate", "missed_answer_rate"}


def check_thresholds(metrics: dict, path: Path | None = None) -> list[str]:
    path = path or EVALS / "thresholds.yaml"
    limits = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    failures = []
    for name, limit in limits.items():
        value = metrics.get(name)
        if value is None:
            failures.append(f"{name}: metric missing")
        elif name in MAX_METRICS and value > limit:
            failures.append(f"{name} = {value} > max {limit}")
        elif name not in MAX_METRICS and value < limit:
            failures.append(f"{name} = {value} < min {limit}")
    return failures


# ---------------------------------------------------------------- judge calibration on human labels

LABELS_HEADER = ["id", "category", "question", "as_of", "groups", "expected_answer", "system_answer", "answer_hash",
                 "human_verdict", "human_note"]
POSITIVE = {"pass", "так", "1", "+", "yes", "true", "ok"}
NEGATIVE = {"fail", "ні", "0", "-", "no", "false"}


def read_label_sheet(path: Path) -> dict[str, dict]:
    """Excel re-saves a CSV with the separator of its locale or of the chosen format (';', tab or ','):
    take whichever the header line uses instead of trusting one."""
    text = path.read_text(encoding="utf-8-sig")
    header = text.split("\n", 1)[0]
    delimiter = max(";\t,", key=header.count)
    return {r["id"]: r for r in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter) if r.get("id")}


def update_label_sheet(rows: list[dict], path: Path | None = None) -> Path:
    """evals/human_labels.csv (';' + UTF-8 BOM: opens correctly in Excel). The judge verdict is NOT in the
    sheet: the human labels blind. A label stays valid while the answer it was given for is unchanged."""
    path = path or EVALS / "human_labels.csv"
    old = read_label_sheet(path) if path.exists() else {}
    current = {r["id"] for r in rows}
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABELS_HEADER, delimiter=";")
        w.writeheader()
        for prev in old.values():                     # a partial run (--ids / --limit) keeps the other rows
            if prev["id"] not in current:
                w.writerow({k: prev.get(k, "") for k in LABELS_HEADER})
        for r in rows:
            prev = old.get(r["id"], {})
            same = prev.get("answer_hash") == r["answer_hash"]
            w.writerow({"id": r["id"], "category": r["category"], "question": r["question"],
                        "as_of": r.get("as_of") or "поточна редакція",
                        "groups": ", ".join(r.get("groups") or ["all"]),
                        "expected_answer": r["expected_answer"], "system_answer": r["answer"],
                        "answer_hash": r["answer_hash"],
                        "human_verdict": prev.get("human_verdict", "") if same else "",
                        "human_note": prev.get("human_note", "") if same else
                        ("відповідь змінилась — розмітити заново" if prev.get("human_verdict") else "")})
    return path


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 3)


def calibrate(rows: list[dict], path: Path | None = None) -> dict:
    path = path or EVALS / "human_labels.csv"
    if not path.exists():
        return {"labeled": 0}
    labels = read_label_sheet(path)
    pairs = []
    for r in rows:
        lab = labels.get(r["id"])
        v = (lab or {}).get("human_verdict", "").strip().casefold()
        if lab and lab.get("answer_hash") == r["answer_hash"] and v in POSITIVE | NEGATIVE:
            pairs.append((r["id"], v in POSITIVE, r["judge"] == "pass", r["judge_reason"]))
    if not pairs:
        return {"labeled": 0}
    human, judged = [p[1] for p in pairs], [p[2] for p in pairs]
    return {"labeled": len(pairs),
            "agreement": round(sum(h == j for h, j in zip(human, judged)) / len(pairs), 3),
            "kappa": cohen_kappa(human, judged),
            "confusion": {"human_pass_judge_pass": sum(h and j for h, j in zip(human, judged)),
                          "human_pass_judge_fail": sum(h and not j for h, j in zip(human, judged)),
                          "human_fail_judge_pass": sum(not h and j for h, j in zip(human, judged)),
                          "human_fail_judge_fail": sum(not h and not j for h, j in zip(human, judged))},
            "disagreements": [{"id": i, "human": "pass" if h else "fail", "judge": "pass" if j else "fail",
                               "judge_reason": reason} for i, h, j, reason in pairs if h != j]}


# ---------------------------------------------------------------- report

def calibration_markdown(calib: dict, min_labels: int = 10, judge: str = JUDGE_PROMPT, model: str = JUDGE_MODEL) -> str:
    lines = [f"# Judge calibration — {judge}", "",
             f"Суддя `{model}` з промптом `{judge}` проти ручних міток `evals/human_labels.csv` "
             f"(мітка діє, доки відповідь не змінилась — `answer_hash`).", ""]
    if not calib.get("labeled"):
        return "\n".join(lines + ["Міток ще немає: заповніть колонку `human_verdict` (так / ні).", ""])
    c = calib["confusion"]
    lines += [f"Розмічено: **{calib['labeled']}**" + ("" if calib["labeled"] >= min_labels else
                                                    f" — замало, потрібно щонайменше {min_labels}"),
              f"Згода: **{calib['agreement']:.0%}**, Cohen's κ = **{calib['kappa']}** "
              "(κ враховує збіг випадково; > 0.6 — суттєва згода, > 0.8 — майже повна).", "",
              "| | суддя pass | суддя fail |", "|---|---|---|",
              f"| людина pass | {c['human_pass_judge_pass']} | {c['human_pass_judge_fail']} |",
              f"| людина fail | {c['human_fail_judge_pass']} | {c['human_fail_judge_fail']} |", ""]
    if calib["disagreements"]:
        lines += ["Розбіжності:", ""] + [f"- **{d['id']}**: людина {d['human']}, суддя {d['judge']} — «{d['judge_reason']}»"
                                         for d in calib["disagreements"]]
    else:
        lines.append("Розбіжностей немає.")
    return "\n".join(lines) + "\n"


def report_markdown(metrics: dict, rows: list[dict], calib: dict) -> str:
    m = metrics
    lines = ["# Answer evaluation", "",
             f"{m['questions']} питань ({m['answerable']} з відповіддю, {m['unanswerable']} без), перевірено людиною: "
             f"{m['verified']}. Генерація: `{rows[0]['model'] if rows else ''}`, промпт `{rows[0]['prompt_version'] if rows else ''}`; "
             f"суддя: `{rows[0].get('judge_model', JUDGE_MODEL) if rows else JUDGE_MODEL}`, "
             f"`{rows[0].get('judge_prompt', JUDGE_PROMPT) if rows else JUDGE_PROMPT}` / `{FAITH_PROMPT}`.", "",
             "| Метрика | Значення | Що означає |", "|---|---|---|",
             f"| abstention_acc | {m['abstention_acc']} | відповів / відмовився правильно |",
             f"| false_answer_rate | {m['false_answer_rate']} | відповів на питання без відповіді (галюцинація) |",
             f"| missed_answer_rate | {m['missed_answer_rate']} | «не знаю», хоча відповідь у корпусі є |",
             f"| key_facts_recall | {m['key_facts_recall']} | ключові факти у відповіді |",
             f"| forbidden_rate | {m['forbidden_rate']} | у відповіді заборонений факт (стара редакція, сусідній випадок, закритий документ) |",
             f"| source_hit | {m['source_hit']} | процитовано очікуваний документ |",
             f"| judge_pass | {m['judge_pass']} | LLM-суддя: відповідь правильна |",
             f"| faithfulness | {m['faithfulness']} | твердження підтверджені своїми джерелами ({m['claims']} тверджень) |",
             f"| вартість генерації | {m['gen_cost_per_1000_usd']} USD / 1000 питань | фактична, з usage.cost OpenRouter |",
             f"| вартість оцінки | {m['eval_cost_per_1000_usd']} USD / 1000 питань | суддя + faithfulness |",
             f"| затримка | {m['avg_latency_s']} с | середня, з reranker-ом на CPU |", "",
             "| Категорія | n | judge_pass | abstention_acc |", "|---|---|---|---|"]
    for cat, v in m["by_category"].items():
        lines.append(f"| {cat} | {v['n']} | {v['judge_pass']} | {v['abstention_acc']} |")
    g = m["gate"]
    lines += ["", f"**Поріг «не знаю» на рівні пошуку:** найменший top-бал серед питань з відповіддю — "
                  f"{g['answerable_min_top']}, найбільший серед питань без відповіді — {g['unanswerable_max_top']}; "
                  f"відмов на рівні пошуку: {g['abstained_by_retrieval']}, на рівні моделі: {g['abstained_by_model']}.", ""]
    if calib.get("labeled"):
        lines += [f"**Калібрування судді:** {calib['labeled']} відповідей розмічено людиною, згода "
                  f"{calib['agreement']:.0%}, Cohen's κ = {calib['kappa']}. Розбіжності: "
                  + (", ".join(f"{d['id']} (людина {d['human']}, суддя {d['judge']})" for d in calib["disagreements"]) or "немає"), ""]
    else:
        lines += ["**Калібрування судді:** розмітка ще не заповнена (`evals/human_labels.csv`, колонка `human_verdict`).", ""]
    lines += ["| id | категорія | статус | суддя | факти | заборонене | джерело | faithfulness |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = r["faithfulness"]
        faith = f"{sum(v['verdict'] == 'supported' for v in f)}/{len(f)}" if f else "—"
        src = "—" if r["source_hit"] is None else ("так" if r["source_hit"] else "ні")
        lines.append(f"| {r['id']} | {r['category']} | {r['status']} | {r['judge']} | {r['key_facts_found']}/{r['key_facts_total']} | "
                     f"{', '.join(r['forbidden_found']) or '—'} | {src} | {faith} |")
    return "\n".join(lines) + "\n"


def write_answer_results(rows: list[dict], metrics: dict, calib: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or EVALS / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "answers_metrics.json").write_text(json.dumps({"metrics": metrics, "judge_calibration": calib},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    md = out_dir / "answers.md"
    md.write_text(report_markdown(metrics, rows, calib), encoding="utf-8")
    return md
