---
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

## Current Coverage (v0.3.0 — 167 Total Units)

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

### Zero-Shot Tokenization Probe — OpenAI BPE Tokenizers (`o200k_base`, `cl100k_base`; 95% Bootstrap CI, `n_boot=2000`)

> **Scope & statistical caveats:** Findings below apply strictly to **OpenAI BPE tokenizers** (`o200k_base`, `cl100k_base`); generalization requires adding XLM-R, mT5, and Andean-adapted tokenizers in a future release. Full-corpus Cholón (`n=728` inflected paradigms in `cholon-nlp-legacy`) is intentionally kept out of this direct comparison because morphological paradigms are not directly comparable to 40–80-item lexical wordlists.

| Lexical Stratum | Entries | Words | `o200k_base` Fertility (95% CI) | Chars/Token (95% CI) | Split Rate ≥2 tok (95% CI) |
|---|---:|---:|---:|---:|---:|
| Spanish (MC 1790 anchor) | 43 | 43 | **1.88** [1.74, 2.02] | 2.81 [2.57, 3.07] | 0.81 [0.70, 0.91] |
| Sechura — Spanish loans (Nivel 1, n=8) | 8 | 8 | **2.50** [2.00, 3.12] | 2.69 [2.38, 3.10] | 0.88 [0.62, 1.00] |
| Sechura — Native (Nivel 1) | 73 | 76 | **2.41** [2.21, 2.62] | 2.35 [2.21, 2.49] | 0.87 [0.79, 0.93] |
| Colán — Native (Nivel 2) | 35 | 36 | **2.22** [1.94, 2.50] | 2.52 [2.32, 2.72] | 0.81 [0.67, 0.92] |
| Catacaos — Native (Nivel 2) | 33 | 34 | **2.50** [2.18, 2.82] | 2.68 [2.51, 2.85] | 0.85 [0.74, 0.97] |
| Cholón — MC 1790 Native (`cholon-nlp-legacy`) | 41 | 41 | **2.22** [1.95, 2.51] | 2.52 [2.34, 2.71] | 0.78 [0.63, 0.90] |

**Bootstrap 95% CIs of Fertility Differences (`tok/word`):**
- **Sechura Native vs. Spanish MC 1790 anchor (robust effect):** `o200k_base` **`+0.52`** `[+0.27, +0.78]`; `cl100k_base` **`+0.51`** `[+0.22, +0.80]` (both 95% difference CIs exclude 0).
- **Sechura Native vs. Sechura Spanish loans (`n=8`, trend only):** `o200k_base` `-0.09` `[-0.72, +0.55]` — severely underpowered (`n=8`); the loan CI `[2.00, 3.12]` also overlaps the Spanish anchor `[1.74, 2.02]`.
- **Sechura MC 1790 Native vs. Cholón MC 1790 Native (matched lexical subset):** `o200k_base` `+0.47` [+0.03, +0.91], `cl100k_base` `+0.39` [-0.06, +0.86] — broadly indistinguishable / underpowered at this sample size (`n=36` vs. `n=41`); not evidence of equivalence.


## Primary Sources & Rights

1. **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (transcribed via Torero 2002: 206–212; facsimile at Biblioteca Virtual Miguel de Cervantes).
2. **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015)**, *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI `10.18800/lexis.201502.005`: **CC BY 4.0** (verified via Crossref; 38/38 attested entries verified directly against Apéndices A–B).
