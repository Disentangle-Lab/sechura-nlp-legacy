"""End-to-end validation suite for sechura-nlp-legacy (v0.2.0)."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from src.database.schema import CSV_COLUMNS
from src.normalize.orthography import SechuraOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_database_files_exist_and_schema_matches() -> None:
    csv_path = REPO_ROOT / "data" / "database" / "sechura_units.csv"
    jsonl_path = REPO_ROOT / "data" / "database" / "sechura_units.jsonl"
    sqlite_path = REPO_ROOT / "data" / "database" / "sechura_corpus.sqlite"

    assert csv_path.exists()
    assert jsonl_path.exists()
    assert sqlite_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)

    # 129 MC (43 Sechura + 43 Colán + 43 Catacaos) + 38 Spruce/Urban (Sechura) = 167
    assert len(rows) == 167
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate unit IDs detected"

    conn = sqlite3.connect(sqlite_path)
    try:
        (db_count,) = conn.execute("SELECT COUNT(*) FROM units").fetchone()
        assert db_count == 167
    finally:
        conn.close()


def test_martinez_companon_parallel_completeness() -> None:
    csv_path = REPO_ROOT / "data" / "database" / "sechura_units.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fin:
        rows = list(csv.DictReader(fin))

    mc_rows = [r for r in rows if r["source"] == "martinez_companon_1790"]
    assert len(mc_rows) == 129
    for lang, expected_gc, expected_tier in [
        ("sechura", "sech1236", "nivel_1_sechura"),
        ("colan", "cola1238", "nivel_2_tallan_comparative"),
        ("catacaos", "cata1293", "nivel_2_tallan_comparative"),
    ]:
        lang_rows = [r for r in mc_rows if r["language"] == lang]
        assert len(lang_rows) == 43
        assert {int(r["line"]) for r in lang_rows} == set(range(1, 44))
        assert all(r["glottocode"] == expected_gc for r in lang_rows)
        assert all(r["tier"] == expected_tier for r in lang_rows)


def test_spruce_1863_urban_2015_completeness_and_key_corrections() -> None:
    csv_path = REPO_ROOT / "data" / "database" / "sechura_units.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fin:
        rows = list(csv.DictReader(fin))

    sp_rows = [r for r in rows if r["source"] == "spruce_1863_urban_2015"]
    assert len(sp_rows) == 38
    assert all(r["language"] == "sechura" for r in sp_rows)
    assert all(r["glottocode"] == "sech1236" for r in sp_rows)
    assert all(r["tier"] == "nivel_1_sechura" for r in sp_rows)

    # MS line 20 ('plantain') is blank in Spruce MS and must not appear
    lines = {int(r["line"]) for r in sp_rows}
    assert 20 not in lines
    assert lines == (set(range(1, 40)) - {20})

    by_line = {int(r["line"]): r for r in sp_rows}
    # Key Urban (2015) critical corrections verified against Apéndice A
    assert by_line[5]["form_raw"] == "kilkil"
    assert by_line[5]["gloss"] == "hawk"
    assert "corazón" in by_line[5]["historical_variant"]

    assert by_line[6]["form_raw"] == "kon’mpar"
    assert by_line[6]["form_norm"] == "kon'mpar"

    assert by_line[7]["form_raw"] == "ludac"
    assert "lutal" in by_line[7]["historical_variant"]

    assert by_line[15]["form_raw"] == "tapa"
    assert by_line[15]["gloss"] == "hearing"
    assert "arenque" in by_line[15]["historical_variant"]

    assert by_line[33]["form_raw"] == "re"
    assert by_line[33]["spanish"] == "cara"
    assert "casa" in by_line[33]["historical_variant"]


def test_orthography_normalizer_preserves_diplomatic_and_normalizes() -> None:
    norm = SechuraOrthographyNormalizer()
    assert norm.normalize("(dioós)", "martinez_companon_1790") == "dioos"
    assert norm.normalize("succla", "martinez_companon_1790") == "sukla"
    assert norm.normalize("chùpchùp", "martinez_companon_1790") == "chupchup"
    assert norm.normalize("mam̂", "martinez_companon_1790") == "mam"
    assert norm.normalize("nuĝ", "martinez_companon_1790") == "nug"
    assert norm.normalize("alhuaca", "martinez_companon_1790") == "alwaka"
    assert norm.normalize("kon’mpar", "spruce_1863") == "kon'mpar"
    assert norm.normalize("cucatama", "spruce_1863") == "kukatama"
    assert norm.normalize("yé", "spruce_1863") == "ye"


def test_cldf_wordlist_integrity() -> None:
    cldf_dir = REPO_ROOT / "data" / "cldf"
    meta_path = cldf_dir / "Wordlist-metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["dc:conformsTo"] == "http://cldf.clld.org/v1.0/terms.rdf#Wordlist"
    assert meta["dc:license"] == "https://creativecommons.org/licenses/by/4.0/"

    with (cldf_dir / "languages.csv").open("r", encoding="utf-8", newline="") as fin:
        langs = {r["ID"]: r for r in csv.DictReader(fin)}
    assert set(langs.keys()) == {"sechura", "colan", "catacaos"}
    assert langs["sechura"]["Glottocode"] == "sech1236"
    assert langs["colan"]["Glottocode"] == "cola1238"
    assert langs["catacaos"]["Glottocode"] == "cata1293"

    with (cldf_dir / "parameters.csv").open("r", encoding="utf-8", newline="") as fin:
        params = {r["ID"] for r in csv.DictReader(fin)}
    assert len(params) >= 70

    with (cldf_dir / "forms.csv").open("r", encoding="utf-8", newline="") as fin:
        forms = list(csv.DictReader(fin))
    assert len(forms) == 167
    assert all(f["Language_ID"] in langs for f in forms)
    assert all(f["Parameter_ID"] in params for f in forms)
    assert (cldf_dir / "sources.bib").exists()


def test_hf_repo_and_dual_license_files() -> None:
    assert (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").find("Apache License") != -1
    assert (REPO_ROOT / "DATA_LICENSE").read_text(encoding="utf-8").find("CC BY 4.0") != -1

    hf_dir = REPO_ROOT / "data" / "processed" / "hf_repo"
    assert (hf_dir / "README.md").exists()
    assert (hf_dir / "DATASHEET.md").exists()
    assert (hf_dir / "units" / "train.parquet").exists()
    assert (hf_dir / "comparative_mc1790" / "train.parquet").exists()


def test_tokenization_probe_bootstrap_cis_and_stratification() -> None:
    probe_path = REPO_ROOT / "data" / "processed" / "tokenization_probe_results.json"
    assert probe_path.exists()
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe["bootstrap_resamples"] >= 1000
    assert probe["confidence_level"] == 0.95

    for tok_name in (
        "o200k_base",
        "cl100k_base",
        "xlm-roberta-base",
        "google/mt5-base",
        "Llamacha/pos_quechua",
        "char",
    ):
        strata = probe["tokenizers"][tok_name]["strata"]
        contrasts = probe["tokenizers"][tok_name]["contrasts"]
        assert strata["sechura_native"]["n_entries"] == 73
        assert strata["sechura_loans"]["n_entries"] == 8
        assert "sechura_native_minus_spanish_anchor" in contrasts
        for s_name, item in strata.items():
            for metric in ("fertility", "tokens_per_char", "tokens_per_byte", "word_char_length", "chars_per_token", "fragmentation_rate"):
                m = item[metric]
                assert m["ci95_low"] <= m["mean"] <= m["ci95_high"], (
                    f"CI violation in {tok_name}/{s_name}/{metric}: {m}"
                )
        for c_name, c in contrasts.items():
            assert c["ci95_low"] <= c["diff"] <= c["ci95_high"], (
                f"Contrast CI violation in {tok_name}/{c_name}: {c}"
            )

    paired = probe["paired_within_stratum"]
    assert "sechura_native" in paired
    for s_name, pdict in paired.items():
        for pname, metrics in pdict.items():
            for mkey in ("fertility", "tokens_per_char", "tokens_per_byte"):
                m = metrics[mkey]
                assert m["ci95_low"] <= m["diff"] <= m["ci95_high"], (
                    f"Paired CI violation in {s_name}/{pname}/{mkey}: {m}"
                )
