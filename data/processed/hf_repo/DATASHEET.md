# Datasheet for Datasets: Sechura / Sec (`sech1236`) & Tallán Comparative Lexicon

Following Gebru et al. (2021), *Datasheets for Datasets*.

## 1. Motivation
- **Purpose:** Provide an open, philologically traceable, machine-readable lexical database (CSV, JSONL, SQLite, Parquet, and CLDF Wordlist) for the extinct **Sechura / Sec** language (`sech1236`, Piura, Peru), paired with parallel **Tallán** comparative data (**Colán** `cola1238`, **Catacaos** `cata1293`).
- **Scope & Separation of Tiers:**
  - **Nivel 1 (`nivel_1_sechura`):** Primary attested Sechura lexicon (43 entries from Martínez Compañón c. 1790 + 38 entries from Richard Spruce 1863 via Matthias Urban 2015 = 81 attested Sechura units).
  - **Nivel 2 (`nivel_2_tallan_comparative`):** Parallel Colán and Catacaos columns from Martínez Compañón (c. 1790) for comparative Sechura–Tallán analysis.
  - **Nivel 3 (Toponymy/Onomastics):** Explicitly excluded from this release to prevent contaminating the attested primary lexicon.

## 2. Composition
- **Instances:** Each row in `sechura_units.csv` represents a single attested lexical item from a historical primary source, with diplomatic spelling (`form_raw`), versioned conservative normalization (`form_norm`), Spanish and English glosses, Glottocode, tier, editorial layer (`MC`/`Spruce`/`Urban`), historical variant, Urban correction, philological note, and Spanish loan flag.
- **Schema Parity:** Replicates the 12 core columns of `cholon-nlp-legacy` so downstream pipelines remain interoperable across extinct Peruvian languages.
- **Direct Verification Policy:** All 38 attested Spruce (1863) entries were verified directly against Urban (2015, Apéndice A pp. 409–411 and Apéndice B manuscript facsimile pp. 412–413). Manuscript line 20 (`'plantain'`) is blank in Spruce's original and is therefore not included as an attested form.

## 3. Collection Process & Rights
- **Martínez Compañón (c. 1782–1790):** *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*), Public Domain. Transcribed via Torero (2002: 206–212) with link to Biblioteca Virtual Miguel de Cervantes facsimile.
- **Richard Spruce (1863, Kew MS `RSP/3/1`) / Matthias Urban (2015):** *"El vocabulario sechurano de Richard Spruce"*, *Lexis* 39(2): 395–413, DOI `10.18800/lexis.201502.005`. Verified via Crossref API as **Open Access CC BY 4.0** (`http://creativecommons.org/licenses/by/4.0`).

## 4. Recommended & Discouraged Uses
- **Recommended:** Zero-shot / out-of-domain evaluation probe for multilingual or Andean tokenizers and LLMs (fertility, character fragmentation, cross-lingual lexical transfer), CLDF-based historical-comparative linguistics, and archival preservation.
- **Discouraged:** Training subword tokenizers (BPE/Unigram) or generative language models from scratch on Sechura (~43–80 attested items is statistically insufficient for tokenizer training).

## 5. Distribution & Licensing
- **Code (`src/`, `tests/`, scripts):** Apache License 2.0 (`LICENSE`).
- **Curated Data & Documentation (`data/`, `docs/`):** Creative Commons Attribution 4.0 International (`DATA_LICENSE` / CC BY 4.0).
