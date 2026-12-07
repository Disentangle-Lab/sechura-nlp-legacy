# Sechura / Sec NLP Legacy (`sech1236`) & Tallán Comparative Lexicon — v0.3.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24949559.svg)](https://doi.org/10.5281/zenodo.24949559)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-makitty%2Fsechura--nlp--legacy-yellow)](https://huggingface.co/datasets/makitty/sechura-nlp-legacy)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code License: Apache 2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE)
[![CLDF 1.0](https://img.shields.io/badge/Format-CLDF%201.0-green.svg)](data/cldf/Wordlist-metadata.json)

**Zenodo DOI (v0.3.0):** https://doi.org/10.5281/zenodo.24949559 (Concept DOI: https://doi.org/10.5281/zenodo.24949558)  
**Hugging Face Dataset:** https://huggingface.co/datasets/makitty/sechura-nlp-legacy

Reproducible computational linguistics database, **CLDF 1.0 Wordlist**, versioned conservative historical orthography normalizer (`v1.0.0`), and **zero-shot evaluation probe** for **Sechura / Sec** (Glottocode: `sech1236`), an extinct language of Piura (northern coast of Peru), paired with parallel **Tallán** comparative data (**Colán** `cola1238` and **Catacaos** `cata1293`).

Designed with direct schema and pipeline parity to [`cholon-nlp-legacy`](https://huggingface.co/datasets/makitty/cholon-nlp-legacy) (Disentangle Lab).

## Scope & Release Tiers

- **Nivel 1 (`nivel_1_sechura`) — Primary Sechura Lexicon (`81` attested entries):**
  - **Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*; Public Domain) — **43 / 43 entries** (`100%` transcribed via Torero 2002: 206–212).
  - **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015)**, *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI [`10.18800/lexis.201502.005`](https://doi.org/10.18800/lexis.201502.005) (**CC BY 4.0**, verified via Crossref) — **38 / 38 attested entries** (`100%` visually verified against Apéndice A pp. 409–411 and Apéndice B manuscript facsimile pp. 412–413; MS line 20 `'plantain'` has no Sechura equivalent). Includes full historical variants from Von Buchwald (1918), Jijón y Caamaño (1945), and Rivet (1949) plus Urban's critical corrections.
- **Nivel 2 (`nivel_2_tallan_comparative`) — Parallel Tallán Comparative Data (`86` attested entries):**
  - **Colán** (`cola1238`) — **43 / 43 entries** from Martínez Compañón (c. 1790).
  - **Catacaos** (`cata1293`) — **43 / 43 entries** from Martínez Compañón (c. 1790).
- **Nivel 3 (Toponymy / Onomastics):** Deferred to a separate future release so primary attested lexical items remain uncontaminated.

## Schema (Parity with `cholon-nlp-legacy` + Sechura Extensions)

- **12 Core Columns:** `id, source, page, line, form_raw, form_norm, spanish, gloss, gloss_status, morph_seg, type, confidence`
- **8 Sechura / Comparative Columns:** `language, glottocode, tier, source_edition (MC|Spruce|Urban), historical_variant, urban_correction, urban_note, is_spanish_loan`

## Tokenization & Evaluation Framing (Zero-Shot Probe)

Because total primary documentation for Sechura is **81 attested lexical entries** (43 MC + 38 Spruce/Urban; 73 native, 8 Spanish loans), **training a subword tokenizer (BPE/Unigram) on Sechura is not statistically meaningful**. This dataset is structured as:
1. A **zero-shot / OOD evaluation probe** with **95% percentile bootstrap confidence intervals** (`n_boot=2000`, `src/evaluation/tokenization_probe.py`), strictly separating native forms (`n=73`) from Spanish loans (`n=8`).
2. A standards-compliant **CLDF 1.0 Wordlist** (`data/cldf/`) for historical-comparative linguistics.

### Current Probe Findings (OpenAI BPE Tokenizers Only: `o200k_base`, `cl100k_base`)
- **Sechura Native (`n=73`) vs. Spanish MC 1790 anchor (`n=43`):** robust fertility increase of **`+0.52` tok/word** (`95% CI [+0.27, +0.78]`) on `o200k_base` and **`+0.51` tok/word** (`95% CI [+0.22, +0.80]`) on `cl100k_base` (bootstrap difference CIs strictly exclude 0).
- **Sechura Spanish loans (`n=8`):** trend only — fertility `2.50 [2.00, 3.12]` (`o200k_base`), overlapping the Spanish anchor `[1.74, 2.02]` due to small sample size (`n=8`); difference vs. native spans 0 (`-0.09 [-0.72, +0.55]`).
- **Matched MC 1790 Sechura (`n=36`) vs. Cholón (`n=41`, `cholon-nlp-legacy`):** indistinguishable / underpowered at this sample size (`cl100k_base`: `+0.39 [-0.06, +0.86]`; `o200k_base`: `+0.47 [+0.03, +0.91]`) — not evidence of equivalence. Full-corpus Cholón (`n=728` inflected paradigms from Mata 1748) is kept out of direct lexical comparisons.
- **Tokenizer scope:** Conclusions are currently limited to **OpenAI BPE tokenizers** (`o200k_base`, `cl100k_base`); XLM-R, mT5, and Andean-adapted tokenizers are planned for cross-family generalization.

## Licensing & Primary Source Rights

- **Code (`src/`, `tests/`, scripts):** [Apache License 2.0](LICENSE)
- **Curated Data & Docs (`data/`, `docs/`):** [CC BY 4.0](DATA_LICENSE)
- **Martínez Compañón (c. 1782–1790):** Public Domain.
- **Urban (2015, *Lexis*):** Open Access **CC BY 4.0** (verified via Crossref API), cited with entry-level traceability.

## Quickstart

```bash
python -m src.database.build_db
python -m src.export.build_cldf
python -m src.evaluation.probe_stats
python -m src.evaluation.tokenization_probe
python -m src.dataset.build_hf_dataset
pytest
```
