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
    tok_order = [
        ("o200k_base", "`o200k_base`"),
        ("cl100k_base", "`cl100k_base`"),
        ("xlm-roberta-base", "`XLM-R`"),
        ("google/mt5-base", "`mT5`"),
        ("Llamacha/pos_quechua", "`QuBERTa (QU)`"),
    ]
    available_toks = [(k, lbl) for k, lbl in tok_order if k in probe["tokenizers"]]
    header_cols = " | ".join(lbl for _, lbl in available_toks)
    sep_cols = " | ".join("---:" for _ in available_toks)

    strata_order = [
        ("spanish_mc1790_anchor", "Spanish (MC 1790 gloss anchor)"),
        ("sechura_loans", "Sechura — loans (trend, `n=8`)"),
        ("sechura_native", "**Sechura — Native (N1)**"),
        ("cholon_mc1790_native", "**Cholón — MC 1790 Native**"),
        ("mochica_lexicon", "**Mochica — Lexicon**"),
        ("puquina_lexicon", "**Puquina — Roots**"),
    ]

    ref_s = probe["tokenizers"][available_toks[0][0]]["strata"]
    tpc_rows = []
    for s_key, s_label in strata_order:
        if s_key not in ref_s:
            continue
        n_ent = ref_s[s_key]["n_entries"]
        wl = ref_s[s_key]["word_char_length"]["mean"]
        cells = []
        for t_key, _ in available_toks:
            tpc = probe["tokenizers"][t_key]["strata"][s_key]["tokens_per_char"]
            cells.append(f"**{tpc['mean']:.3f}** [{tpc['ci95_low']:.3f}, {tpc['ci95_high']:.3f}]")
        tpc_rows.append(f"| {s_label} | {n_ent} | {wl:.2f} | " + " | ".join(cells) + " |")
    tpc_table = "\n".join(tpc_rows)

    diff_rows = []
    for t_key, t_lbl in available_toks:
        c_f = probe["tokenizers"][t_key]["contrasts"]
        c_t = probe["tokenizers"][t_key]["contrasts_tokens_per_char"]
        c_b = probe["tokenizers"][t_key]["contrasts_tokens_per_byte"]
        df_sp = c_f["sechura_native_minus_spanish_anchor"]
        dt_sp = c_t["sechura_native_minus_spanish_anchor"]
        db_sp = c_b["sechura_native_minus_spanish_anchor"]
        df_ch = c_f.get("sechura_mc1790_native_minus_cholon_mc1790_native")
        ch_str = (
            f"`{df_ch['diff']:+.2f}` [{df_ch['ci95_low']:+.2f}, {df_ch['ci95_high']:+.2f}]"
            if df_ch
            else "—"
        )
        diff_rows.append(
            f"| {t_lbl} | **`{df_sp['diff']:+.2f}`** [{df_sp['ci95_low']:+.2f}, {df_sp['ci95_high']:+.2f}] | "
            f"**`{dt_sp['diff']:+.3f}`** [{dt_sp['ci95_low']:+.3f}, {dt_sp['ci95_high']:+.3f}] | "
            f"**`{db_sp['diff']:+.3f}`** [{db_sp['ci95_low']:+.3f}, {db_sp['ci95_high']:+.3f}] | {ch_str} |"
        )
    diff_table = "\n".join(diff_rows)

    paired = probe.get("paired_within_stratum", {})
    paired_rows = []
    for s_key, s_label in strata_order:
        if s_key not in paired:
            continue
        qx_f = paired[s_key]["quberta_minus_xlmr"]["fertility"]
        qx_t = paired[s_key]["quberta_minus_xlmr"]["tokens_per_char"]
        qm_t = paired[s_key]["quberta_minus_mt5"]["tokens_per_char"]
        paired_rows.append(
            f"| {s_label} | {qx_f['n_paired_words']} | "
            f"`{qx_f['diff']:+.3f}` [{qx_f['ci95_low']:+.3f}, {qx_f['ci95_high']:+.3f}] | "
            f"`{qx_t['diff']:+.4f}` [{qx_t['ci95_low']:+.4f}, {qx_t['ci95_high']:+.4f}] | "
            f"`{qm_t['diff']:+.4f}` [{qm_t['ci95_low']:+.4f}, {qm_t['ci95_high']:+.4f}] |"
        )
    paired_table = "\n".join(paired_rows)

    return f"""
### Zero-Shot Multi-Family Tokenization Probe — Length-Controlled & Paired Contrasts (95% Bootstrap CI, `n_boot={probe['bootstrap_resamples']}`)

> **Methodological controls & limitations:**
> 1. **Unit-granularity control:** Puquina (`roots`), Mochica (`lexicon`), and Sechura/Cholón (`colonial wordlists`) are distinct unit types with different mean word lengths (`4.68`–`5.36` chars). Raw fertility should **not** be compared directly across languages; we report **`tokens/char`** as a length control and **paired within-stratum tokenizer contrasts** on identical words.
> 2. **Spanish anchor limitation:** The Spanish reference (`n=43`) is a 1790 single-word gloss list (Martínez Compañón), useful as a historical-gloss anchor rather than a general modern Spanish corpus.
> 3. **Andean tokenizer caveat:** With a single Southern Quechua tokenizer (`Llamacha/pos_quechua`, Apache-2.0), differences relative to `XLM-R`/`mT5` are framed as **hypotheses ("consistent with...")**, because areal/linguistic affinity cannot be separated from single-model corpus size or domain specificity.

#### A. Length-Controlled Fragmentation (`tokens/char`, 95% Bootstrap CI)

| Stratum | `n` | Mean len | {header_cols} |
|---|---:|---:|{sep_cols}|
{tpc_table}

#### B. Between-Stratum Bootstrap 95% Difference CIs

| Tokenizer | Sechura Native − Spanish (`Δ tok/word`) | Sechura Native − Spanish (`Δ tok/char`) | Sechura Native − Spanish (`Δ tok/byte`, NFC) | Sechura MC − Cholón MC (`Δ tok/word`) |
|---|---:|---:|---:|---:|
{diff_table}

#### C. Paired Within-Stratum Tokenizer Contrasts (Identical Words)

| Stratum | Paired words | `QuBERTa − XLM-R` (`Δ tok/word`) | `QuBERTa − XLM-R` (`Δ tok/char`) | `QuBERTa − mT5` (`Δ tok/char`) |
|---|---:|---:|---:|---:|
{paired_table}

- **What the data solidly support:** Sechura Native (`n=73`) fragments more than the 1790 Spanish gloss anchor across all 5 tokenizers; this penalty **persists after controlling for both character length (`tok/char`) and UTF-8 NFC byte length (`tok/byte`)** (all 5 difference CIs exclude 0), though orthographic punctuation/diacritics (e.g. `kon'mpar`, `ñ`) may still contribute to subword splits. Sechura vs. Cholón (MC 1790) is indistinguishable across 4/5 tokenizers (the marginal `o200k_base` CI `[+0.03, +0.91]` is not treated as a difference across 5 uncorrected tests).
- **Small paired effect sizes & hypotheses (not causal claims):** Paired within-stratum `QuBERTa − XLM-R` differences are **small in practical magnitude** (`0.02`–`0.04 tok/char`, i.e., `~0.1`–`0.2` tokens per 5-character word): in Puquina roots (`-0.0184 [-0.0348, -0.0023]`), the upper CI bound nearly touches `0`; in Mochica (`+0.0363 [+0.0232, +0.0485]`); in Sechura Native (`-0.0040 [-0.0367, +0.0296]`, null). These patterns are *consistent with* orthographic/areal hypotheses, but testing causality requires multiple independent Andean tokenizers.
"""


def _render_hf_readme(stats: dict[str, Any], probe: dict[str, Any] | None = None) -> str:
    ls = stats["language_summary"]
    sim = stats["mc1790_native_lexical_similarity"]

    return f"""---
language:
  - es
  - en
license: cc-by-4.0
pretty_name: Sechura / Sec (sech1236) & Tallán Comparative Lexicon (v0.5.0)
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

# Sechura / Sec (`sech1236`) & Tallán Comparative Lexicon — v0.5.0

A traceable historical lexical database, CLDF Wordlist, versioned orthography normalizer (`v1.0.0`), and zero-shot evaluation probe for **Sechura / Sec** (Glottocode: `sech1236`, extinct language of Piura, northern coast of Peru), paired with parallel **Tallán** comparative data (**Colán** `cola1238` and **Catacaos** `cata1293`) from Martínez Compañón (c. 1782–1790) and Richard Spruce's (1863) Sechura vocabulary critically edited by Matthias Urban (2015, *Lexis*, CC BY 4.0).

- **Zenodo DOI (v0.3.0):** https://doi.org/10.5281/zenodo.24949559 (Concept DOI: https://doi.org/10.5281/zenodo.24949558)
- **GitHub Repository:** https://github.com/Disentangle-Lab/sechura-nlp-legacy
- **Data License:** CC BY 4.0 (`DATA_LICENSE`)
- **Code License:** Apache License 2.0 (`LICENSE`)
- **Pipeline Parity:** Replicates the 12-column schema of `cholon-nlp-legacy` and adds Sechura/comparative provenance columns (`language`, `glottocode`, `tier`, `source_edition`, `historical_variant`, `urban_correction`, `urban_note`, `is_spanish_loan`).

## Current Coverage (v0.5.0 — {stats['total_units']} Total Units)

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
