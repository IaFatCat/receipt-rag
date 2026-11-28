"""Ingestion tests on the fixture corpus (tests/fixtures/corpus). Run: pytest -q"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "corpus"
sys.path.insert(0, str(ROOT))

REQUIRED = ["chunk_id", "doc_id", "title", "source", "doc_type", "section", "points", "context_header", "access",
            "valid_from", "valid_to", "is_current", "doc_hash", "chunk_hash", "chunk_index", "n_tokens", "text",
            "pipeline_version", "ingested_at"]


@pytest.fixture(scope="module")
def out(tmp_path_factory) -> dict:
    data = tmp_path_factory.mktemp("data")
    shutil.copytree(FIXTURE / "raw", data / "raw")
    shutil.copy(FIXTURE / "sources.yaml", data / "sources.yaml")
    env = {**os.environ, "RAG_DATA_DIR": str(data), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(ROOT / "main.py"), "ingest"], env=env, cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, f"main.py ingest failed:\n{proc.stderr[-3000:]}"
    processed = data / "processed"
    chunks = [json.loads(l) for l in (processed / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    report = json.loads((processed / "chunking_report.json").read_text(encoding="utf-8"))
    return {"chunks": chunks, "report": report, "docs": report["documents"],
            "text": "\n".join(c["text"] for c in chunks), "processed": processed}


def by_doc(out: dict, doc_id: str) -> list[dict]:
    return [c for c in out["chunks"] if c["doc_id"] == doc_id]


# ---------------------------------------------------------------- extraction and cleaning

def test_site_chrome_and_html_boilerplate_removed(out):
    for junk in ("Kodeksy.com.ua", "Поставити питання юристу", "Ця копія може бути застаріла", "dataLayer",
                 "cookies", "Чи була корисна", "Усі права захищено"):
        assert junk not in out["text"], junk


def test_amendment_notes_moved_out_of_text(out):
    assert "{Із змінами" not in out["text"]
    assert out["docs"]["kmu_98_ed2013"]["amendment_notes"] == 1


def test_numero_sign_survives_unicode_normalization(out):
    assert "№ 98-2011-п" in by_doc(out, "kmu_98_ed2013")[0]["section"]


def test_pdf_headers_page_numbers_and_hyphenation(out):
    pdf = "\n".join(c["text"] for c in by_doc(out, "pamiatka"))
    assert "Головне управління ДПС — для платників податків" not in pdf
    assert "Сторінка 1 з 2" not in pdf
    assert "затверджені наказом Мінфіну" in pdf


def test_zir_question_kept_as_section_and_labels_structured(out):
    chunks = by_doc(out, "zir_2")
    assert all(c["section"].startswith("Який розмір добових не включається до доходу?") for c in chunks)
    assert any(c["section"].endswith("Коротка відповідь") for c in chunks)
    assert any(c["section"].endswith("Повна відповідь") for c in chunks)
    assert "Детальніше в повній відповіді" not in out["text"]
    assert "Повернутися назад" not in out["text"]


def test_heading_with_br_becomes_nested_path(out):
    path = by_doc(out, "pku_st170")[0]["section_path"]
    assert path[:2] == ["Податковий кодекс України", "Стаття 170. Особливості оподаткування окремих видів доходів"]


def test_missing_file_is_reported_not_fatal(out):
    assert out["docs"]["missing_doc"]["status"] == "missing"


def test_at_least_two_formats(out):
    assert len(out["report"]["formats"]) >= 2


# ---------------------------------------------------------------- dedup and editions

def test_near_duplicate_keeps_newer(out):
    assert out["docs"]["zir_1"]["status"] == "near_duplicate"
    assert out["docs"]["zir_2"]["status"] == "ok"


def test_editions_get_validity_period_and_both_stay(out):
    old, new = out["docs"]["pol_2024"], out["docs"]["pol_2025"]
    assert old["status"] == new["status"] == "ok"
    assert old["valid_to"] == new["valid_from"] == "2025-07-01"
    assert old["is_current"] is False and new["is_current"] is True


def test_unchanged_section_of_new_edition_is_not_deduplicated(out):
    sections = {c["section"].split(" › ")[-1] for c in by_doc(out, "pol_2025")}
    assert "1. Загальні положення" in sections


def test_edition_date_parsed_from_text(out):
    assert out["docs"]["kmu_98_ed2013"]["valid_from"] == "2013-02-28"


# ---------------------------------------------------------------- chunking

def test_legal_point_keeps_its_subpoints(out):
    chunk = next(c for c in by_doc(out, "pku_st170") if "170.9.1." in c["text"])
    assert "а) добові витрати" in chunk["text"] and "б) не більше 80 євро" in chunk["text"]
    assert "пп. 170.9.1" in chunk["points"]


def test_enumeration_without_markers_stays_with_its_lead_in(out):
    chunk = next(c for c in by_doc(out, "pku_st170") if "170.9.3." in c["text"])
    assert "до країн, в'їзд до яких здійснюється за наявності візи" in chunk["text"]
    assert not any(c["text"][:1].islower() for c in out["chunks"])


def test_roman_numeral_sections_are_headings():
    from rag.ingest.chunking import parse_sections
    secs = parse_sections("II. Порядок відрядження в межах України\n4. Строк не може перевищувати 30 днів.\n"
                          "III. Порядок відрядження за кордон\n4. Строк не може перевищувати 60 днів.")
    assert [s.path for s in secs] == [["II. Порядок відрядження в межах України"], ["III. Порядок відрядження за кордон"]]


def test_heading_continuation_line_joins_heading():
    from rag.ingest.chunking import parse_sections
    secs = parse_sections("Додаток 1\nдо постанови Кабінету Міністрів України\nСУМИ витрат на відрядження")
    assert secs[0].path == ["Додаток 1 до постанови Кабінету Міністрів України"]


def test_faq_bold_questions_become_sections(out):
    sections = {c["section"].split(" › ")[-1] for c in by_doc(out, "faq")}
    assert "Що робити, якщо чек загублено?" in sections
    lost = next(c for c in by_doc(out, "faq") if c["section"].endswith("чек загублено?"))
    assert "дублікат" in lost["text"] and "Слип" not in lost["text"]


def test_paren_points_in_rro_law(out):
    points = [p for c in by_doc(out, "rro_st3") for p in c["points"]]
    assert points == ["п. 1)", "п. 2)", "п. 3)"]


def test_oversized_point_continuations_repeat_lead_in():
    from rag.ingest.chunking import Unit, n_tokens, split_unit
    lead = "170.2.2. До доходу включаються суми, отримані у разі:"
    items = [f"операції номер {i} з інвестиційним активом, що належав платнику податку;" for i in range(60)]
    parts = split_unit(Unit("point", [lead, *items], "пп. 170.2.2"), 120)
    assert len(parts) > 1 and all(n_tokens(p) <= 120 for p in parts)
    assert all(p.startswith("170.2.2.") for p in parts)


def test_tables_stay_whole_with_header(out):
    chunk = next(c for c in out["chunks"] if "| Польща | 40 | 180 |" in c["text"])
    assert "| Держава | Добові, дол. США | Проживання, дол. США |" in chunk["text"]
    assert chunk["section"].endswith("Додаток 1")


def test_structural_beats_fixed_on_split_units(out):
    s, f = out["report"]["chunking"]["structural"], out["report"]["chunking"]["fixed"]
    assert s["units_split"] == 0 and s["cut_table_rows"] == 0 and s["starts_mid_sentence"] == 0
    assert s["max_tokens"] <= 400


# ---------------------------------------------------------------- metadata

def test_chunk_fields_and_unique_ids(out):
    ids = [c["chunk_id"] for c in out["chunks"]]
    assert len(ids) == len(set(ids))
    for c in out["chunks"]:
        missing = [k for k in REQUIRED if k not in c]
        assert not missing, (c["chunk_id"], missing)


def test_access_groups_from_sources(out):
    assert all(c["access"] == ["accounting"] for c in by_doc(out, "limity"))
    assert all(c["access"] == ["all"] for c in by_doc(out, "faq"))


def test_manifest_has_dataset_version(out):
    manifest = json.loads((out["processed"] / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["dataset_version"]) == 16


# ---------------------------------------------------------------- unit tests

def test_normalize_units():
    from rag.ingest.normalize import dehyphenate, normalize, strip_running_lines
    assert dehyphenate("секре-\nтар") == "секретар"
    assert dehyphenate("Івано-\nФранківськ") == "Івано-\nФранківськ"
    assert strip_running_lines(["Шапка\nтекст 1\nСтор. 1", "Шапка\nтекст 2\nСтор. 2"])[0].startswith("текст 1")
    text, _ = normalize("Наказ № 601 від 22.11.2024 р.​ — п’ятий")
    assert text == "Наказ № 601 від 22.11.2024 р. — п'ятий"


def test_point_labels_and_headings():
    from rag.ingest.chunking import heading_of, point_label
    assert point_label("170.9.1. витрати на відрядження") == "пп. 170.9.1"
    assert point_label("2. Установити, що в разі коли...") == "п. 2"
    assert point_label("2. Порядок відрядження") is None            # short title, not a point
    assert heading_of("Стаття 170. Особливості оподаткування")[0] == 4
    assert heading_of("Розділ II. Службові відрядження за кордон")[0] == 2
