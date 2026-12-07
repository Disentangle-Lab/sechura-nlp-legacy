"""Build the publishable Hugging Face dataset repository for Sechura / Sec (sech1236).

Outputs under ``data/processed/hf_repo/``:
  - ``units/train.parquet`` & ``units/train.jsonl`` (all Nivel 1 + Nivel 2 traceable units)
  - ``comparative_mc1790/train.parquet`` & ``.jsonl`` (43-row parallel Sechura / Colán / Catacaos table)
  - ``README.md`` (Hugging Face YAML Dataset Card)
  - ``DATASHEET.md`` (Gebru et al. 2021 Datasheet for Datasets)
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "sechura_units.csv"
STATS_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"
PROBE_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe_results.json"
DATASHEET_SRC = REPO_ROOT / "docs" / "DATASHEET.md"
HF_DIR = REPO_ROOT / "data" / "processed" / "hf_repo"


def _write_jsonl_and_parquet(records: list[dict[str, Any]], stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fout:
        for r in records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    if records:
        pq.write_table(pa.Table.from_pylist(records), stem.with_suffix(".parquet"))


def _render_probe_section(probe: dict[str, Any] | None) -> str:
    if not probe:
        return ""
    s_o200 = probe["tokenizers"]["o200k_base"]["strata"]
    c_o200 = probe["tokenizers"]["o200k_base"]["contrasts"]
    c_cl100 = probe["tokenizers"]["cl100k_base"]["contrasts"]
    # Strictly lexical strata only (40-81 items); Cholón full corpus (n=728 inflected
    # paradigms from Mata 1748) is intentionally excluded from direct comparison.
    order = [
        ("spanish_mc1790_anchor", "Spanish (MC 1790 anchor)"),
        ("sechura_loans", "Sechura — Spanish loans (Nivel 1, n=8)"),
        ("sechura_native", "Sechura — Native (Nivel 1)"),
        ("colan_native", "Colán — Native (Nivel 2)"),
        ("catacaos_native", "Catacaos — Native (Nivel 2)"),
        ("cholon_mc1790_native", "Cholón — MC 1790 Native (`cholon-nlp-legacy`)"),
    ]
    rows = []
    for key, label in order:
        if key not in s_o200:
            continue
        item = s_o200[key]
        f = item["fertility"]
        cpt = item["chars_per_token"]
        fr = item["fragmentation_rate"]
        rows.append(
            f"| {label} | {item['n_entries']} | {item['n_words']} | "
            f"**{f['mean']:.2f}** [{f['ci95_low']:.2f}, {f['ci95_high']:.2f}] | "
            f"{cpt['mean']:.2f} [{cpt['ci95_low']:.2f}, {cpt['ci95_high']:.2f}] | "
            f"{fr['mean']:.2f} [{fr['ci95_low']:.2f}, {fr['ci95_high']:.2f}] |"
        )
    table = "\n".join(rows)
    diff_sp_o200 = c_o200["sechura_native_minus_spanish_anchor"]
    diff_sp_cl100 = c_cl100["sechura_native_minus_spanish_anchor"]
    diff_nl_o200 = c_o200["sechura_native_minus_loans"]
    diff_mc_o200 = c_o200.get("sechura_mc1790_native_minus_cholon_mc1790_native")
    diff_mc_cl100 = c_cl100.get("sechura_mc1790_native_minus_cholon_mc1790_native")

    mc_line = ""
    if diff_mc_o200 and diff_mc_cl100:
        mc_line = (
            f"\n- **Sechura MC 1790 Native vs. Cholón MC 1790 Native (matched lexical subset):** "
            f"`o200k_base` `{diff_mc_o200['diff']:+.2f}` [{diff_mc_o200['ci95_low']:+.2f}, {diff_mc_o200['ci95_high']:+.2f}], "
            f"`cl100k_base` `{diff_mc_cl100['diff']:+.2f}` [{diff_mc_cl100['ci95_low']:+.2f}, {diff_mc_cl100['ci95_high']:+.2f}] — "
            f"broadly indistinguishable / underpowered at this sample size (`n=36` vs. `n=41`); not evidence of equivalence."
        )

    return f"""
### Zero-Shot Tokenization Probe — OpenAI BPE Tokenizers (`o200k_base`, `cl100k_base`; 95% Bootstrap CI, `n_boot={probe['bootstrap_resamples']}`)

> **Scope & statistical caveats:** Findings below apply strictly to **OpenAI BPE tokenizers** (`o200k_base`, `cl100k_base`); generalization requires adding XLM-R, mT5, and Andean-adapted tokenizers in a future release. Full-corpus Cholón (`n=728` inflected paradigms in `cholon-nlp-legacy`) is intentionally kept out of this direct comparison because morphological paradigms are not directly comparable to 40–80-item lexical wordlists.

| Lexical Stratum | Entries | Words | `o200k_base` Fertility (95% CI) | Chars/Token (95% CI) | Split Rate ≥2 tok (95% CI) |
|---|---:|---:|---:|---:|---:|
{table}

**Bootstrap 95% CIs of Fertility Differences (`tok/word`):**
- **Sechura Native vs. Spanish MC 1790 anchor (robust effect):** `o200k_base` **`{diff_sp_o200['diff']:+.2f}`** `[{diff_sp_o200['ci95_low']:+.2f}, {diff_sp_o200['ci95_high']:+.2f}]`; `cl100k_base` **`{diff_sp_cl100['diff']:+.2f}`** `[{diff_sp_cl100['ci95_low']:+.2f}, {diff_sp_cl100['ci95_high']:+.2f}]` (both 95% difference CIs exclude 0).
- **Sechura Native vs. Sechura Spanish loans (`n=8`, trend only):** `o200k_base` `{diff_nl_o200['diff']:+.2f}` `[{diff_nl_o200['ci95_low']:+.2f}, {diff_nl_o200['ci95_high']:+.2f}]` — severely underpowered (`n=8`); the loan CI `[2.00, 3.12]` also overlaps the Spanish anchor `[1.74, 2.02]`.{mc_line}
"""


def _render_hf_readme(stats: dict[str, Any], probe: dict[str, Any] | None = None) -> str:
    ls = stats["language_summary"]
    sim = stats["mc1790_native_lexical_similarity"]

    return f"""---
language:
  - es
  - en
license: cc-by-4.0
pretty_name: Sechura / Sec (sech1236) & Tallán Comparative Lexicon (v0.3.0)
size_categories:
  - n<1K
task_categories:
  - translation
  - other
tags:
  - sechura
  - sec
  - tallan
  - colan
  - catacaos
  - extinct-languages
  - endangered-languages
  - historical-linguistics
  - cldf
  - evaluation-probe
  - peru
configs:
  - config_name: units
    default: true
    data_files:
      - split: train
        path: units/train.parquet
  - config_name: comparative_mc1790
    data_files:
      - split: train
        path: comparative_mc1790/train.parquet
---

# Sechura / Sec (`sech1236`) & Tallán Comparative Lexicon — v0.3.0

A traceable historical lexical database, CLDF Wordlist, versioned orthography normalizer (`v1.0.0`), and zero-shot evaluation probe for **Sechura / Sec** (Glottocode: `sech1236`, extinct language of Piura, northern coast of Peru), paired with parallel **Tallán** comparative data (**Colán** `cola1238` and **Catacaos** `cata1293`) from Martínez Compañón (c. 1782–1790) and Richard Spruce's (1863) Sechura vocabulary critically edited by Matthias Urban (2015, *Lexis*, CC BY 4.0).

- **Zenodo DOI (v0.3.0):** https://doi.org/10.5281/zenodo.24949559 (Concept DOI: https://doi.org/10.5281/zenodo.24949558)
- **GitHub Repository:** https://github.com/Disentangle-Lab/sechura-nlp-legacy
- **Data License:** CC BY 4.0 (`DATA_LICENSE`)
- **Code License:** Apache License 2.0 (`LICENSE`)
- **Pipeline Parity:** Replicates the 12-column schema of `cholon-nlp-legacy` and adds Sechura/comparative provenance columns (`language`, `glottocode`, `tier`, `source_edition`, `historical_variant`, `urban_correction`, `urban_note`, `is_spanish_loan`).

## Current Coverage (v0.3.0 — {stats['total_units']} Total Units)

| Language | Glottocode | Tier | Total Units | Native Units | Spanish Loans | Mean Native Length (chars) |
|---|---|---|---:|---:|---:|---:|
| **Sechura** | `sech1236` | `nivel_1_sechura` | {ls['sechura']['total_units']} | {ls['sechura']['native_units']} | {ls['sechura']['spanish_loans']} | {ls['sechura']['mean_native_char_length']} |
| **Colán** | `cola1238` | `nivel_2_tallan_comparative` | {ls['colan']['total_units']} | {ls['colan']['native_units']} | {ls['colan']['spanish_loans']} | {ls['colan']['mean_native_char_length']} |
| **Catacaos** | `cata1293` | `nivel_2_tallan_comparative` | {ls['catacaos']['total_units']} | {ls['catacaos']['native_units']} | {ls['catacaos']['spanish_loans']} | {ls['catacaos']['mean_native_char_length']} |

- **Nivel 1 (`nivel_1_sechura`, 81 units):** 43 entries from Martínez Compañón (c. 1790, Estampa IV) + **38 attested entries** from Richard Spruce (1863, Kew MS `RSP/3/1`) verified directly against Matthias Urban (2015, *Lexis* 39(2): 395–413, Apéndices A–B, DOI `10.18800/lexis.201502.005`, CC BY 4.0; MS line 20 `'plantain'` is blank). {stats['spruce_urban_summary']['entries_with_urban_correction_or_alt']} of the 38 Spruce entries document critical corrections or alternative readings by Urban relative to Von Buchwald (1918), Jijón y Caamaño (1945), or Rivet (1949).
- **Nivel 2 (`nivel_2_tallan_comparative`, 86 units):** 43 Colán + 43 Catacaos parallel entries from Martínez Compañón (c. 1790).

## Comparative Lexical Similarity (MC 1790 Native Pairs)

| Language Pair | Native Pairs Compared | Mean Normalized Levenshtein Similarity |
|---|---:|---:|
| Sechura vs. Colán | {sim['sechura_vs_colan']['compared_native_pairs']} | {sim['sechura_vs_colan']['mean_normalized_levenshtein_sim']:.4f} |
| Sechura vs. Catacaos | {sim['sechura_vs_catacaos']['compared_native_pairs']} | {sim['sechura_vs_catacaos']['mean_normalized_levenshtein_sim']:.4f} |
| Colán vs. Catacaos | {sim['colan_vs_catacaos']['compared_native_pairs']} | {sim['colan_vs_catacaos']['mean_normalized_levenshtein_sim']:.4f} |

## Tokenization & Evaluation Scope

With ~43–80 total attested entries across all historical sources, Sechura **cannot** be used to train a subword tokenizer (BPE/Unigram) meaningfully. This corpus is explicitly designed as a **zero-shot evaluation probe** (fertility, fragmentation, and cross-lingual transfer probing on pretrained multilingual or Andean models with 95% bootstrap CIs) and a standardized **CLDF** resource for historical linguistics.
{_render_probe_section(probe)}

## Primary Sources & Rights

1. **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (transcribed via Torero 2002: 206–212; facsimile at Biblioteca Virtual Miguel de Cervantes).
2. **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015)**, *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI `10.18800/lexis.201502.005`: **CC BY 4.0** (verified via Crossref; 38/38 attested entries verified directly against Apéndices A–B).
"""


def build_hf_dataset() -> dict[str, Any]:
    with DB_CSV.open("r", encoding="utf-8", newline="") as fin:
        raw_rows = list(csv.DictReader(fin))

    units_records: list[dict[str, Any]] = []
    mc_parallel: dict[int, dict[str, Any]] = defaultdict(dict)

    for r in raw_rows:
        rec = dict(r)
        rec["line"] = int(r["line"])
        rec["is_spanish_loan"] = str(r["is_spanish_loan"]).lower() in {"true", "1"}
        units_records.append(rec)

        if r["source"] == "martinez_companon_1790":
            ln = int(r["line"])
            mc_parallel[ln]["line"] = ln
            mc_parallel[ln]["spanish"] = r["spanish"]
            mc_parallel[ln]["gloss"] = r["gloss"].replace(" (Spanish loan)", "")
            lang = r["language"]
            mc_parallel[ln][f"{lang}_raw"] = r["form_raw"]
            mc_parallel[ln][f"{lang}_norm"] = r["form_norm"]
            mc_parallel[ln][f"{lang}_is_loan"] = rec["is_spanish_loan"]

    parallel_records = [mc_parallel[k] for k in sorted(mc_parallel)]

    _write_jsonl_and_parquet(units_records, HF_DIR / "units" / "train")
    _write_jsonl_and_parquet(parallel_records, HF_DIR / "comparative_mc1790" / "train")

    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    probe = json.loads(PROBE_JSON.read_text(encoding="utf-8")) if PROBE_JSON.exists() else None
    (HF_DIR / "README.md").write_text(_render_hf_readme(stats, probe), encoding="utf-8")

    if DATASHEET_SRC.exists():
        shutil.copy2(DATASHEET_SRC, HF_DIR / "DATASHEET.md")

    return {
        "hf_dir": str(HF_DIR),
        "units": len(units_records),
        "comparative_mc1790": len(parallel_records),
    }


def main() -> None:
    res = build_hf_dataset()
    print(f"Built HF repo under {res['hf_dir']}: {res['units']} units, {res['comparative_mc1790']} parallel rows")


if __name__ == "__main__":
    main()
