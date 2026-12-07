# Sechura / Sec NLP Legacy (`sech1236`) & Tallán Comparative Lexicon — v0.5.0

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

### Multi-Family Probe Results — Length-Controlled & Paired Contrasts (95% Bootstrap CI, `n_boot=2000`)

Evaluated across **3 tokenizer families**: OpenAI BPE (`o200k_base`, `cl100k_base`), SentencePiece Unigram (`xlm-roberta-base` [MIT], `google/mt5-base` [Apache-2.0]), and Southern Quechua BPE (`Llamacha/pos_quechua` [Apache-2.0]). Because Puquina (roots, mean len `4.68`), Mochica (lexicon, `4.83`), and Sechura/Cholón (colonial wordlists, `5.34`–`5.36`) represent distinct unit types, raw fertility is **not** compared directly across languages; below we report length-controlled **`tokens/char`** and **paired within-stratum tokenizer contrasts** on identical words.

| Stratum | `n` | Mean len | `o200k_base` (`tok/char`) | `XLM-R` (`tok/char`) | `QuBERTa` (`tok/char`) | Paired `QuBERTa − XLM-R` (`Δ tok/char`, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Spanish (MC 1790 gloss anchor) | 43 | 5.02 | 0.385 [0.355, 0.417] | 0.286 [0.250, 0.326] | 0.344 [0.314, 0.373] | `+0.0574` `[+0.0177, +0.0966]` |
| Sechura — loans (trend, `n=8`) | 8 | 6.62 | 0.388 [0.323, 0.453] | 0.347 [0.273, 0.432] | 0.372 [0.299, 0.445] | `+0.0251` `[-0.0446, +0.0844]` |
| **Sechura — Native (N1)** | 73 | 5.36 | **0.453** [0.429, 0.476] | **0.436** [0.406, 0.467] | **0.432** [0.406, 0.459] | `-0.0040` `[-0.0367, +0.0296]` |
| **Cholón — MC 1790 Native** | 41 | 5.34 | **0.423** [0.388, 0.460] | **0.452** [0.411, 0.502] | **0.440** [0.406, 0.473] | `-0.0123` `[-0.0664, +0.0355]` |
| **Mochica — Lexicon** | 507 | 4.83 | **0.559** [0.545, 0.574] | **0.595** [0.579, 0.612] | **0.631** [0.615, 0.648] | `+0.0363` `[+0.0232, +0.0485]` |
| **Puquina — Roots** | 321 | 4.68 | **0.428** [0.418, 0.440] | **0.419** [0.406, 0.433] | **0.401** [0.387, 0.415] | `-0.0184` `[-0.0348, -0.0023]` |

**Calibrated interpretation & limitations:**
- **Solid finding:** Sechura Native (`n=73`) fragments more than the 1790 Spanish gloss anchor across all 5 tokenizers (`Δ tok/word` from `+0.51` to `+0.92`); this penalty **persists after controlling for character length (`tok/char`) and UTF-8 NFC byte length (`tok/byte`: `+0.063` to `+0.139`, all 5 CIs excluding 0)**, while noting that orthographic diacritics/apostrophes (e.g. `kon'mpar`, `ñ`) may still affect subword splits.
- **Sechura vs. Cholón (MC 1790):** Indistinguishable in 4/5 tokenizers; the marginal `o200k_base` CI (`+0.47 [+0.03, +0.91]`) is not presented as a difference under 5 uncorrected tests.
- **Small paired effect sizes & hypotheses (not causal claims):** Within-stratum paired `QuBERTa − XLM-R` effects are **small in practical magnitude** (`0.02`–`0.04 tok/char`, roughly `0.1`–`0.2` tokens per 5-character word): in Puquina roots (`-0.0184 [-0.0348, -0.0023]`), the upper CI bound nearly touches `0`; in Mochica (`+0.0363 [+0.0232, +0.0485]`); in Sechura Native (`-0.0040`, null). This is *consistent with* orthographic/areal hypotheses, but a single Quechua tokenizer cannot separate areal affinity from model corpus size/domain.
- **Spanish anchor limitation:** The Spanish anchor is a 1790 single-word gloss list (Martínez Compañón), not a general modern Spanish corpus.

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
