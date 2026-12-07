# Sechura / Sec NLP Legacy (`sech1236`) & Tallán Comparative Lexicon — v0.4.0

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

### Multi-Family 4-Language Probe Results (95% Bootstrap CI, `n_boot=2000`)

Evaluated across **3 tokenizer families**: OpenAI BPE (`o200k_base`, `cl100k_base`), SentencePiece Unigram (`xlm-roberta-base` [MIT], `google/mt5-base` [Apache-2.0]), and Andean Southern Quechua BPE (`Llamacha/pos_quechua` [Apache-2.0]). Full-corpus Cholón (`n=728` inflected paradigms) is excluded from direct lexical comparison.

| Lexical Stratum | `n` | `o200k_base` | `cl100k_base` | `XLM-R` | `mT5` | `QuBERTa (QU)` |
|---|---:|---:|---:|---:|---:|---:|
| Spanish (MC 1790 anchor) | 43 | **1.88** [1.74, 2.02] | **2.07** [1.88, 2.28] | **1.37** [1.23, 1.53] | **1.77** [1.58, 1.95] | **1.67** [1.53, 1.81] |
| Sechura — loans (trend, `n=8`) | 8 | **2.50** [2.00, 3.12] | **2.50** [1.88, 3.38] | **2.25** [1.75, 2.88] | **2.38** [1.88, 2.88] | **2.50** [1.88, 3.38] |
| **Sechura — Native (N1)** | 73 | **2.41** [2.21, 2.62] | **2.58** [2.37, 2.80] | **2.29** [2.08, 2.50] | **2.32** [2.11, 2.54] | **2.28** [2.08, 2.47] |
| **Cholón — MC 1790 Native** | 41 | **2.22** [1.95, 2.51] | **2.44** [2.12, 2.76] | **2.34** [2.05, 2.66] | **2.34** [2.05, 2.66] | **2.37** [2.02, 2.73] |
| **Mochica — Lexicon** | 507 | **2.65** [2.54, 2.76] | **2.83** [2.71, 2.94] | **2.80** [2.69, 2.91] | **2.98** [2.87, 3.10] | **3.01** [2.88, 3.13] |
| **Puquina — Roots** | 321 | **1.97** [1.90, 2.05] | **2.14** [2.06, 2.22] | **1.93** [1.84, 2.01] | **1.92** [1.84, 2.00] | **1.81** [1.73, 1.89] |

**Bootstrap 95% CIs of Fertility Differences (`tok/word`):**
- **Sechura Native − Spanish MC 1790 (robust across all 5 tokenizers):** `o200k_base` **`+0.52`** `[+0.27, +0.78]`, `cl100k_base` **`+0.51`** `[+0.22, +0.80]`, `XLM-R` **`+0.92`** `[+0.65, +1.17]`, `mT5` **`+0.55`** `[+0.28, +0.81]`, `QuBERTa (QU)` **`+0.60`** `[+0.36, +0.85]`.
- **Sechura MC 1790 − Cholón MC 1790 (`n=36` vs. `n=41`):** indistinguishable at this `n` on 4/5 tokenizers (`cl100k_base` `+0.39 [-0.06, +0.86]`, `XLM-R` `+0.21 [-0.24, +0.67]`, `mT5` `+0.19 [-0.26, +0.63]`, `QuBERTa` `+0.19 [-0.28, +0.66]`; `o200k_base` `+0.47 [+0.03, +0.91]`).
- **Areal transfer check (`QuBERTa (QU)`):** Southern Quechua BPE lowers fertility on **Puquina** roots (`1.81 [1.73, 1.89]`, Altiplano contact zone), increases it on **Mochica** (`3.01 [2.88, 3.13]`), and provides no transfer gain on **Sechura** (`2.28 [2.08, 2.47]`).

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
