"""Zero-shot multi-family tokenization probe (v2.0.0) across 4 extinct Peruvian languages.

Tokenizers probed (zero-shot, NO training on Sechura):
  - OpenAI BPE:           o200k_base (~200k), cl100k_base (~100k)
  - SentencePiece Unigram: xlm-roberta-base (250k, MIT), google/mt5-base (250k, Apache-2.0)
  - Andean (Quechua):     Llamacha/pos_quechua (Southern Quechua Byte-level BPE / QuBERTa, Apache-2.0)
  - Ceiling baseline:     char (character-level)

4-language unified lexical comparison (all strictly lexical strata, separated from
inflected paradigms):
  1. Sechura (sech1236)  — Nivel 1 Native (n=73), Spanish loans (n=8), MC 1790 Native (n=36)
  2. Cholón (chol1284)   — Matched MC 1790 Native (n=41) from cholon-nlp-legacy
  3. Mochica (moch1259)  — Unique lexical forms from mochica-nlp-legacy CLDF forms.csv
  4. Puquina (puq)       — 334 lexical roots from puquina-nlp-legacy lexicon/train.jsonl
  + Tallán Nivel 2 (Colán n=35, Catacaos n=33) and Spanish MC 1790 anchor (n=43).

Every metric and every cross-stratum contrast reports 95% percentile bootstrap CIs
(n_boot=2000, seed=42).
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Callable

import tiktoken
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SECHURA_CSV = REPO_ROOT / "data" / "database" / "sechura_units.csv"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe_results.json"

CHOLON_CSV_CANDIDATES = [
    REPO_ROOT.parent / "cholon-nlp-legacy" / "data" / "database" / "cholon_units.csv",
    Path(r"C:\Users\maria\.gemini\antigravity\scratch\cholon-nlp-legacy\data\database\cholon_units.csv"),
]
MOCHICA_CSV_CANDIDATES = [
    REPO_ROOT.parent / "mochica-nlp-legacy" / "data" / "cldf" / "forms.csv",
    Path(r"C:\Users\maria\.gemini\antigravity\scratch\mochica-nlp-legacy\data\cldf\forms.csv"),
]
PUQUINA_JSONL_CANDIDATES = [
    REPO_ROOT.parent / "puquina-nlp-legacy" / "data" / "processed" / "hf_repo" / "lexicon" / "train.jsonl",
    Path(r"C:\Users\maria\.gemini\antigravity\scratch\puquina-nlp-legacy\data\processed\hf_repo\lexicon\train.jsonl"),
]


def _first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _bootstrap_ci(
    values: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_val = sum(values) / n
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean_val, 4),
            "ci95_low": round(mean_val, 4),
            "ci95_high": round(mean_val, 4),
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "ci95_low": round(boot_means[int(0.025 * n_boot)], 4),
        "ci95_high": round(boot_means[int(0.975 * n_boot)], 4),
    }


def _bootstrap_diff_ci(
    group_a: list[float],
    group_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if not group_a or not group_b:
        return {"diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_a = sum(group_a) / len(group_a)
    mean_b = sum(group_b) / len(group_b)
    rng = random.Random(seed)
    na, nb = len(group_a), len(group_b)
    diffs: list[float] = []
    for _ in range(n_boot):
        ma = sum(group_a[rng.randrange(na)] for _ in range(na)) / na
        mb = sum(group_b[rng.randrange(nb)] for _ in range(nb)) / nb
        diffs.append(ma - mb)
    diffs.sort()
    return {
        "diff": round(mean_a - mean_b, 4),
        "ci95_low": round(diffs[int(0.025 * n_boot)], 4),
        "ci95_high": round(diffs[int(0.975 * n_boot)], 4),
    }


def _extract_word_tokens(forms: list[str]) -> list[str]:
    words: list[str] = []
    for f in forms:
        for w in f.strip().split():
            if w:
                words.append(w)
    return words


def _probe_stratum(
    forms: list[str],
    tokenizer_fn: Callable[[str], list[Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    words = _extract_word_tokens(forms)
    fertilities: list[float] = []
    chars_per_tok: list[float] = []
    is_split: list[float] = []
    for w in words:
        toks = tokenizer_fn(w)
        k = max(len(toks), 1)
        fertilities.append(float(k))
        chars_per_tok.append(len(w) / k)
        is_split.append(1.0 if k >= 2 else 0.0)
    return {
        "n_entries": len(forms),
        "n_words": len(words),
        "fertility": _bootstrap_ci(fertilities, n_boot=n_boot, seed=seed),
        "chars_per_token": _bootstrap_ci(chars_per_tok, n_boot=n_boot, seed=seed + 1),
        "fragmentation_rate": _bootstrap_ci(is_split, n_boot=n_boot, seed=seed + 2),
        "_raw_fertilities": fertilities,
    }


def _load_strata() -> tuple[dict[str, list[str]], dict[str, str | None]]:
    with SECHURA_CSV.open("r", encoding="utf-8", newline="") as fin:
        sec_rows = list(csv.DictReader(fin))

    strata: dict[str, list[str]] = {
        "spanish_mc1790_anchor": [],
        "sechura_loans": [],
        "sechura_native": [],
        "sechura_mc1790_native": [],
        "sechura_spruce1863_native": [],
        "colan_native": [],
        "colan_loans": [],
        "catacaos_native": [],
        "catacaos_loans": [],
    }

    seen_spanish_lines: set[int] = set()
    for r in sec_rows:
        is_loan = str(r["is_spanish_loan"]).lower() in {"true", "1"}
        lang = r["language"]
        form = r["form_norm"]
        if lang == "sechura":
            if is_loan:
                strata["sechura_loans"].append(form)
            else:
                strata["sechura_native"].append(form)
                if r["source"] == "martinez_companon_1790":
                    strata["sechura_mc1790_native"].append(form)
                elif r["source"] == "spruce_1863_urban_2015":
                    strata["sechura_spruce1863_native"].append(form)
        elif lang == "colan":
            (strata["colan_loans"] if is_loan else strata["colan_native"]).append(form)
        elif lang == "catacaos":
            (strata["catacaos_loans"] if is_loan else strata["catacaos_native"]).append(form)

        if r["source"] == "martinez_companon_1790":
            ln = int(r["line"])
            if ln not in seen_spanish_lines:
                seen_spanish_lines.add(ln)
                sp_word = r["spanish"].split(",")[0].strip().lower()
                strata["spanish_mc1790_anchor"].append(sp_word)

    external_sources: dict[str, str | None] = {
        "cholon": None,
        "mochica": None,
        "puquina": None,
    }

    # 1. Cholón (cholon-nlp-legacy) — matched MC 1790 lexical subset
    cholon_csv = _first_existing(CHOLON_CSV_CANDIDATES)
    if cholon_csv is not None:
        external_sources["cholon"] = str(cholon_csv)
        strata["cholon_mc1790_native"] = []
        with cholon_csv.open("r", encoding="utf-8", newline="") as fin:
            for r in csv.DictReader(fin):
                if r.get("source") != "martinez_companon_1790":
                    continue
                gloss_low = r.get("gloss", "").lower()
                raw = r.get("cholon_raw", "").strip()
                norm = r.get("cholon_norm", "").strip()
                is_loan = ("loan" in gloss_low) or (raw.startswith("(") and raw.endswith(")"))
                if not is_loan and norm:
                    strata["cholon_mc1790_native"].append(norm)

    # 2. Mochica (mochica-nlp-legacy) — unique lexical headwords (lowercase, stripped)
    mochica_csv = _first_existing(MOCHICA_CSV_CANDIDATES)
    if mochica_csv is not None:
        external_sources["mochica"] = str(mochica_csv)
        seen_moch: set[str] = set()
        moch_forms: list[str] = []
        with mochica_csv.open("r", encoding="utf-8", newline="") as fin:
            for r in csv.DictReader(fin):
                raw = r.get("Raw_Form", "").strip().lower()
                if not raw or raw.startswith("("):
                    continue
                # Strip leading/trailing punctuation/hyphens for clean lexical comparison
                clean = raw.strip("-.,;:()[]{} ")
                if clean and clean not in seen_moch:
                    seen_moch.add(clean)
                    moch_forms.append(clean)
        strata["mochica_lexicon"] = moch_forms

    # 3. Puquina (puquina-nlp-legacy) — 334 lexical roots (strip root-final hyphen '-')
    puquina_jsonl = _first_existing(PUQUINA_JSONL_CANDIDATES)
    if puquina_jsonl is not None:
        external_sources["puquina"] = str(puquina_jsonl)
        seen_puq: set[str] = set()
        puq_forms: list[str] = []
        with puquina_jsonl.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                hw = str(rec.get("headword", "")).strip().lower().strip("- ")
                if hw and hw not in seen_puq:
                    seen_puq.add(hw)
                    puq_forms.append(hw)
        strata["puquina_lexicon"] = puq_forms

    return strata, external_sources


def _build_tokenizers() -> tuple[dict[str, Callable[[str], list[Any]]], dict[str, dict[str, Any]]]:
    enc_o200k = tiktoken.get_encoding("o200k_base")
    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    tok_xlmr = AutoTokenizer.from_pretrained("xlm-roberta-base")
    tok_mt5 = AutoTokenizer.from_pretrained("google/mt5-base")
    tok_qubert = AutoTokenizer.from_pretrained("Llamacha/pos_quechua")

    tokenizers: dict[str, Callable[[str], list[Any]]] = {
        "o200k_base": enc_o200k.encode,
        "cl100k_base": enc_cl100k.encode,
        "xlm-roberta-base": lambda s: tok_xlmr.encode(s, add_special_tokens=False),
        "google/mt5-base": lambda s: tok_mt5.encode(s, add_special_tokens=False),
        "Llamacha/pos_quechua": lambda s: tok_qubert.encode(s, add_special_tokens=False),
        "char": list,
    }
    tok_meta = {
        "o200k_base": {"family": "OpenAI BPE", "vocab_size": enc_o200k.n_vocab, "license": "MIT (tiktoken)"},
        "cl100k_base": {"family": "OpenAI BPE", "vocab_size": enc_cl100k.n_vocab, "license": "MIT (tiktoken)"},
        "xlm-roberta-base": {"family": "SentencePiece Unigram", "vocab_size": tok_xlmr.vocab_size, "license": "MIT"},
        "google/mt5-base": {"family": "SentencePiece Unigram", "vocab_size": tok_mt5.vocab_size, "license": "Apache-2.0"},
        "Llamacha/pos_quechua": {"family": "Andean BPE (Southern Quechua / QuBERTa)", "vocab_size": tok_qubert.vocab_size, "license": "Apache-2.0"},
        "char": {"family": "Character baseline", "vocab_size": None, "license": "N/A"},
    }
    return tokenizers, tok_meta


def run_probe(n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    strata, external_sources = _load_strata()
    tokenizers, tok_meta = _build_tokenizers()

    results_by_tok: dict[str, Any] = {}
    for tok_name, tok_fn in tokenizers.items():
        tok_out: dict[str, Any] = {
            "metadata": tok_meta[tok_name],
            "strata": {},
            "contrasts": {},
        }
        raw_cache: dict[str, list[float]] = {}
        for s_name, forms in strata.items():
            res = _probe_stratum(forms, tok_fn, n_boot=n_boot, seed=seed)
            raw_cache[s_name] = res.pop("_raw_fertilities")
            tok_out["strata"][s_name] = res

        # Key scientific contrasts with 95% bootstrap CIs of differences
        contrast_pairs = [
            ("sechura_native_minus_spanish_anchor", "sechura_native", "spanish_mc1790_anchor"),
            ("sechura_native_minus_loans", "sechura_native", "sechura_loans"),
            ("sechura_mc1790_native_minus_cholon_mc1790_native", "sechura_mc1790_native", "cholon_mc1790_native"),
            ("cholon_mc1790_native_minus_spanish_anchor", "cholon_mc1790_native", "spanish_mc1790_anchor"),
            ("mochica_lexicon_minus_spanish_anchor", "mochica_lexicon", "spanish_mc1790_anchor"),
            ("puquina_lexicon_minus_spanish_anchor", "puquina_lexicon", "spanish_mc1790_anchor"),
            ("sechura_native_minus_mochica_lexicon", "sechura_native", "mochica_lexicon"),
            ("sechura_native_minus_puquina_lexicon", "sechura_native", "puquina_lexicon"),
        ]
        for cname, a, b in contrast_pairs:
            if a in raw_cache and b in raw_cache:
                tok_out["contrasts"][cname] = _bootstrap_diff_ci(
                    raw_cache[a], raw_cache[b], n_boot=n_boot, seed=seed
                )

        results_by_tok[tok_name] = tok_out

    payload = {
        "probe_version": "2.0.0",
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": seed,
        "confidence_level": 0.95,
        "external_corpora": external_sources,
        "methodological_note": (
            "Zero-shot multi-family evaluation probe across 4 extinct Peruvian languages "
            "(Sechura, Cholón MC 1790, Mochica lexicon, Puquina roots) + Spanish MC 1790 anchor. "
            "All metrics and contrasts report 95% percentile bootstrap CIs. Full-corpus Cholón "
            "(n=728 inflected paradigms) is excluded from direct lexical comparison."
        ),
        "tokenizers": results_by_tok,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    res = run_probe()
    print(f"Saved v2.0.0 multi-family probe (n_boot={res['bootstrap_resamples']}) -> {OUT_JSON}")
    for tok in ["o200k_base", "cl100k_base", "xlm-roberta-base", "google/mt5-base", "Llamacha/pos_quechua"]:
        s = res["tokenizers"][tok]["strata"]
        c = res["tokenizers"][tok]["contrasts"]
        print(f"\n=== {tok} ===")
        for k in [
            "spanish_mc1790_anchor",
            "sechura_loans",
            "sechura_native",
            "cholon_mc1790_native",
            "mochica_lexicon",
            "puquina_lexicon",
        ]:
            if k in s:
                f = s[k]["fertility"]
                print(
                    f"  {k:24s} (n={s[k]['n_entries']:3d}): "
                    f"fert={f['mean']:.2f} [{f['ci95_low']:.2f}, {f['ci95_high']:.2f}]"
                )
        d_sp = c["sechura_native_minus_spanish_anchor"]
        print(f"  DIFF sechura_native - spanish: {d_sp['diff']:+.2f} [{d_sp['ci95_low']:+.2f}, {d_sp['ci95_high']:+.2f}]")
        if "sechura_mc1790_native_minus_cholon_mc1790_native" in c:
            d_ch = c["sechura_mc1790_native_minus_cholon_mc1790_native"]
            print(f"  DIFF sechura_mc - cholon_mc:   {d_ch['diff']:+.2f} [{d_ch['ci95_low']:+.2f}, {d_ch['ci95_high']:+.2f}]")


if __name__ == "__main__":
    main()
