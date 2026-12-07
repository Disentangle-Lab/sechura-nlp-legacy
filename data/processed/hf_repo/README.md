---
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

## Current Coverage (v0.5.0 — 167 Total Units)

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

### Zero-Shot Multi-Family Tokenization Probe — Length-Controlled & Paired Contrasts (95% Bootstrap CI, `n_boot=2000`)

> **Methodological controls & limitations:**
> 1. **Unit-granularity control:** Puquina (`roots`), Mochica (`lexicon`), and Sechura/Cholón (`colonial wordlists`) are distinct unit types with different mean word lengths (`4.68`–`5.36` chars). Raw fertility should **not** be compared directly across languages; we report **`tokens/char`** as a length control and **paired within-stratum tokenizer contrasts** on identical words.
> 2. **Spanish anchor limitation:** The Spanish reference (`n=43`) is a 1790 single-word gloss list (Martínez Compañón), useful as a historical-gloss anchor rather than a general modern Spanish corpus.
> 3. **Andean tokenizer caveat:** With a single Southern Quechua tokenizer (`Llamacha/pos_quechua`, Apache-2.0), differences relative to `XLM-R`/`mT5` are framed as **hypotheses ("consistent with...")**, because areal/linguistic affinity cannot be separated from single-model corpus size or domain specificity.

#### A. Length-Controlled Fragmentation (`tokens/char`, 95% Bootstrap CI)

| Stratum | `n` | Mean len | `o200k_base` | `cl100k_base` | `XLM-R` | `mT5` | `QuBERTa (QU)` |
|---|---:|---:|---: | ---: | ---: | ---: | ---:|
| Spanish (MC 1790 gloss anchor) | 43 | 5.02 | **0.385** [0.355, 0.417] | **0.419** [0.385, 0.457] | **0.286** [0.250, 0.326] | **0.362** [0.324, 0.402] | **0.344** [0.314, 0.373] |
| Sechura — loans (trend, `n=8`) | 8 | 6.38 | **0.386** [0.338, 0.432] | **0.381** [0.325, 0.442] | **0.352** [0.295, 0.415] | **0.381** [0.309, 0.469] | **0.378** [0.331, 0.426] |
| **Sechura — Native (N1)** | 73 | 5.36 | **0.453** [0.429, 0.476] | **0.488** [0.464, 0.512] | **0.436** [0.406, 0.467] | **0.439** [0.411, 0.467] | **0.432** [0.406, 0.459] |
| **Cholón — MC 1790 Native** | 41 | 5.34 | **0.423** [0.388, 0.460] | **0.464** [0.428, 0.503] | **0.452** [0.411, 0.502] | **0.450** [0.405, 0.508] | **0.440** [0.406, 0.473] |
| **Mochica — Lexicon** | 507 | 4.83 | **0.559** [0.545, 0.574] | **0.596** [0.581, 0.612] | **0.595** [0.579, 0.612] | **0.653** [0.629, 0.677] | **0.631** [0.615, 0.648] |
| **Puquina — Roots** | 321 | 4.68 | **0.428** [0.418, 0.440] | **0.463** [0.452, 0.474] | **0.419** [0.406, 0.433] | **0.423** [0.406, 0.440] | **0.401** [0.387, 0.415] |

#### B. Between-Stratum Bootstrap 95% Difference CIs

| Tokenizer | Sechura Native − Spanish (`Δ tok/word`) | Sechura Native − Spanish (`Δ tok/char`) | Sechura Native − Spanish (`Δ tok/byte`, NFC) | Sechura MC − Cholón MC (`Δ tok/word`) |
|---|---:|---:|---:|---:|
| `o200k_base` | **`+0.52`** [+0.27, +0.78] | **`+0.068`** [+0.029, +0.106] | **`+0.063`** [+0.029, +0.096] | `+0.47` [+0.03, +0.91] |
| `cl100k_base` | **`+0.51`** [+0.22, +0.80] | **`+0.068`** [+0.025, +0.112] | **`+0.066`** [+0.029, +0.103] | `+0.39` [-0.06, +0.86] |
| `XLM-R` | **`+0.92`** [+0.65, +1.17] | **`+0.150`** [+0.101, +0.199] | **`+0.139`** [+0.097, +0.181] | `+0.21` [-0.24, +0.67] |
| `mT5` | **`+0.55`** [+0.28, +0.81] | **`+0.076`** [+0.028, +0.124] | **`+0.071`** [+0.028, +0.114] | `+0.19` [-0.26, +0.63] |
| `QuBERTa (QU)` | **`+0.60`** [+0.36, +0.85] | **`+0.089`** [+0.051, +0.131] | **`+0.084`** [+0.047, +0.125] | `+0.19` [-0.28, +0.66] |

#### C. Paired Within-Stratum Tokenizer Contrasts (Identical Words)

| Stratum | Paired words | `QuBERTa − XLM-R` (`Δ tok/word`) | `QuBERTa − XLM-R` (`Δ tok/char`) | `QuBERTa − mT5` (`Δ tok/char`) |
|---|---:|---:|---:|---:|
| Spanish (MC 1790 gloss anchor) | 43 | `+0.302` [+0.116, +0.488] | `+0.0574` [+0.0177, +0.0966] | `-0.0186` [-0.0589, +0.0256] |
| Sechura — loans (trend, `n=8`) | 8 | `+0.250` [-0.250, +0.750] | `+0.0251` [-0.0446, +0.0844] | `-0.0030` [-0.0875, +0.0857] |
| **Sechura — Native (N1)** | 76 | `-0.013` [-0.197, +0.158] | `-0.0040` [-0.0367, +0.0296] | `-0.0064` [-0.0393, +0.0255] |
| **Cholón — MC 1790 Native** | 41 | `+0.024` [-0.195, +0.244] | `-0.0123` [-0.0664, +0.0355] | `-0.0103` [-0.0785, +0.0456] |
| **Mochica — Lexicon** | 642 | `+0.212` [+0.151, +0.270] | `+0.0363` [+0.0232, +0.0485] | `-0.0219` [-0.0410, -0.0031] |
| **Puquina — Roots** | 343 | `-0.117` [-0.190, -0.047] | `-0.0184` [-0.0348, -0.0023] | `-0.0221` [-0.0393, -0.0058] |

- **What the data solidly support:** Sechura Native (`n=73`) fragments more than the 1790 Spanish gloss anchor across all 5 tokenizers; this penalty **persists after controlling for both character length (`tok/char`) and UTF-8 NFC byte length (`tok/byte`)** (all 5 difference CIs exclude 0), though orthographic punctuation/diacritics (e.g. `kon'mpar`, `ñ`) may still contribute to subword splits. Sechura vs. Cholón (MC 1790) is indistinguishable across 4/5 tokenizers (the marginal `o200k_base` CI `[+0.03, +0.91]` is not treated as a difference across 5 uncorrected tests).
- **Small paired effect sizes & hypotheses (not causal claims):** Paired within-stratum `QuBERTa − XLM-R` differences are **small in practical magnitude** (`0.02`–`0.04 tok/char`, i.e., `~0.1`–`0.2` tokens per 5-character word): in Puquina roots (`-0.0184 [-0.0348, -0.0023]`), the upper CI bound nearly touches `0`; in Mochica (`+0.0363 [+0.0232, +0.0485]`); in Sechura Native (`-0.0040 [-0.0367, +0.0296]`, null). These patterns are *consistent with* orthographic/areal hypotheses, but testing causality requires multiple independent Andean tokenizers.


## Primary Sources & Rights

1. **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (transcribed via Torero 2002: 206–212; facsimile at Biblioteca Virtual Miguel de Cervantes).
2. **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015)**, *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI `10.18800/lexis.201502.005`: **CC BY 4.0** (verified via Crossref; 38/38 attested entries verified directly against Apéndices A–B).
