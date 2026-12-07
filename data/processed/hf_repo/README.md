---
language:
  - es
  - en
license: cc-by-4.0
pretty_name: Sechura / Sec (sech1236) & Tallán Comparative Lexicon (v0.4.0)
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

# Sechura / Sec (`sech1236`) & Tallán Comparative Lexicon — v0.4.0

A traceable historical lexical database, CLDF Wordlist, versioned orthography normalizer (`v1.0.0`), and zero-shot evaluation probe for **Sechura / Sec** (Glottocode: `sech1236`, extinct language of Piura, northern coast of Peru), paired with parallel **Tallán** comparative data (**Colán** `cola1238` and **Catacaos** `cata1293`) from Martínez Compañón (c. 1782–1790) and Richard Spruce's (1863) Sechura vocabulary critically edited by Matthias Urban (2015, *Lexis*, CC BY 4.0).

- **Zenodo DOI (v0.3.0):** https://doi.org/10.5281/zenodo.24949559 (Concept DOI: https://doi.org/10.5281/zenodo.24949558)
- **GitHub Repository:** https://github.com/Disentangle-Lab/sechura-nlp-legacy
- **Data License:** CC BY 4.0 (`DATA_LICENSE`)
- **Code License:** Apache License 2.0 (`LICENSE`)
- **Pipeline Parity:** Replicates the 12-column schema of `cholon-nlp-legacy` and adds Sechura/comparative provenance columns (`language`, `glottocode`, `tier`, `source_edition`, `historical_variant`, `urban_correction`, `urban_note`, `is_spanish_loan`).

## Current Coverage (v0.4.0 — 167 Total Units)

| Language | Glottocode | Tier | Total Units | Native Units | Spanish Loans | Mean Native Length (chars) |
|---|---|---|---:|---:|---:|---:|
| **Sechura** | `sech1236` | `nivel_1_sechura` | 81 | 73 | 8 | 5.62 |
| **Colán** | `cola1238` | `nivel_2_tallan_comparative` | 43 | 35 | 8 | 5.57 |
| **Catacaos** | `cata1293` | `nivel_2_tallan_comparative` | 43 | 33 | 10 | 6.76 |

- **Nivel 1 (`nivel_1_sechura`, 81 units):** 43 entries from Martínez Compañón (c. 1790, Estampa IV) + **38 attested entries** from Richard Spruce (1863, Kew MS `RSP/3/1`) verified directly against Matthias Urban (2015, *Lexis* 39(2): 395–413, Apéndices A–B, DOI `10.18800/lexis.201502.005`, CC BY 4.0; MS line 20 `'plantain'` is blank). 23 of the 38 Spruce entries document critical corrections or alternative readings by Urban relative to Von Buchwald (1918), Jijón y Caamaño (1945), or Rivet (1949).
- **Nivel 2 (`nivel_2_tallan_comparative`, 86 units):** 43 Colán + 43 Catacaos parallel entries from Martínez Compañón (c. 1790).

## Comparative Lexical Similarity (MC 1790 Native Pairs)

| Language Pair | Native Pairs Compared | Mean Normalized Levenshtein Similarity |
|---|---:|---:|
| Sechura vs. Colán | 34 | 0.1952 |
| Sechura vs. Catacaos | 31 | 0.2025 |
| Colán vs. Catacaos | 30 | 0.5085 |

## Tokenization & Evaluation Scope

With ~43–80 total attested entries across all historical sources, Sechura **cannot** be used to train a subword tokenizer (BPE/Unigram) meaningfully. This corpus is explicitly designed as a **zero-shot evaluation probe** (fertility, fragmentation, and cross-lingual transfer probing on pretrained multilingual or Andean models with 95% bootstrap CIs) and a standardized **CLDF** resource for historical linguistics.

### Zero-Shot Multi-Family Tokenization Probe — 4 Extinct Peruvian Languages (95% Bootstrap CI, `n_boot=2000`)

Probed across **3 tokenizer families** (zero-shot, no training on Sechura): **OpenAI BPE** (`o200k_base`, `cl100k_base`), **SentencePiece Unigram** (`xlm-roberta-base` [MIT], `google/mt5-base` [Apache-2.0]), and **Andean Southern Quechua BPE** (`Llamacha/pos_quechua` [Apache-2.0]). Full-corpus Cholón (`n=728` inflected paradigms) is excluded from direct lexical comparison.

| Lexical Stratum | `n` | `o200k_base` | `cl100k_base` | `XLM-R` | `mT5` | `QuBERTa (QU)` |
|---|---:|---: | ---: | ---: | ---: | ---:|
| Spanish (MC 1790 anchor) | 43 | **1.88** [1.74, 2.02] | **2.07** [1.88, 2.28] | **1.37** [1.23, 1.53] | **1.77** [1.58, 1.95] | **1.67** [1.53, 1.81] |
| Sechura — loans (n=8, trend) | 8 | **2.50** [2.00, 3.12] | **2.50** [1.88, 3.38] | **2.25** [1.75, 2.88] | **2.38** [1.88, 2.88] | **2.50** [1.88, 3.38] |
| **Sechura — Native (N1)** | 73 | **2.41** [2.21, 2.62] | **2.58** [2.37, 2.80] | **2.29** [2.08, 2.50] | **2.32** [2.11, 2.54] | **2.28** [2.08, 2.47] |
| **Cholón — MC 1790 Native** | 41 | **2.22** [1.95, 2.51] | **2.44** [2.12, 2.76] | **2.34** [2.05, 2.66] | **2.34** [2.05, 2.66] | **2.37** [2.02, 2.73] |
| **Mochica — Lexicon** | 507 | **2.65** [2.54, 2.76] | **2.83** [2.71, 2.94] | **2.80** [2.69, 2.91] | **2.98** [2.87, 3.10] | **3.01** [2.88, 3.13] |
| **Puquina — Roots** | 321 | **1.97** [1.90, 2.05] | **2.14** [2.06, 2.22] | **1.93** [1.84, 2.01] | **1.92** [1.84, 2.00] | **1.81** [1.73, 1.89] |

#### Bootstrap 95% CIs of Fertility Differences (`tok/word`)

| Tokenizer | Sechura Native − Spanish MC 1790 | Sechura MC 1790 − Cholón MC 1790 |
|---|---:|---:|
| `o200k_base` | **`+0.52`** [+0.27, +0.78] | `+0.47` [+0.03, +0.91] |
| `cl100k_base` | **`+0.51`** [+0.22, +0.80] | `+0.39` [-0.06, +0.86] |
| `XLM-R` | **`+0.92`** [+0.65, +1.17] | `+0.21` [-0.24, +0.67] |
| `mT5` | **`+0.55`** [+0.28, +0.81] | `+0.19` [-0.26, +0.63] |
| `QuBERTa (QU)` | **`+0.60`** [+0.36, +0.85] | `+0.19` [-0.28, +0.66] |

- **Robust across all 5 tokenizers (3 families):** Sechura Native (`n=73`) incurs a statistically positive fertility penalty over the Spanish MC 1790 anchor (`+0.51` to `+0.92` tok/word; all five 95% difference CIs strictly exclude 0), including under an Andean Quechua tokenizer (`+0.60 [+0.36, +0.85]`).
- **Sechura MC 1790 vs. Cholón MC 1790 (`n=36` vs. `n=41`):** Indistinguishable at this sample size across 4/5 tokenizers (CIs span 0 on `cl100k_base`, `XLM-R`, `mT5`, and `QuBERTa`); not evidence of equivalence.
- **Sechura Spanish loans (`n=8`):** Trend only (wide CIs overlapping the Spanish anchor due to `n=8`).


## Primary Sources & Rights

1. **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (transcribed via Torero 2002: 206–212; facsimile at Biblioteca Virtual Miguel de Cervantes).
2. **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015)**, *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI `10.18800/lexis.201502.005`: **CC BY 4.0** (verified via Crossref; 38/38 attested entries verified directly against Apéndices A–B).
