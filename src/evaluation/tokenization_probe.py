"""Zero-shot multi-family tokenization probe (v3.0.0) with paired within-stratum CIs & length control.

Methodological upgrades in v3.0.0 (repo v0.5.0):
  1. Adds `tokens_per_char` (tokens / character) and `mean_word_char_length` with 95%
     bootstrap CIs as explicit word-length controls. Raw fertility across Puquina roots,
     Mochica lexical forms, and Sechura/Cholón colonial wordlists is NOT directly
     comparable because unit granularity and character length differ.
  2. Computes **paired within-stratum bootstrap 95% CIs** comparing tokenizers on the
     exact same word tokens (e.g. `QuBERTa - XLM-R`, `QuBERTa - mT5`, `QuBERTa - o200k_base`,
     `o200k_base - XLM-R`) for both `fertility` and `tokens_per_char`.
  3. Preserves between-stratum bootstrap difference CIs (e.g. Sechura Native - Spanish
     MC 1790 anchor; Sechura MC 1790 - Cholón MC 1790) for both `fertility` and `tokens_per_char`.
"""

from __future__ import annotations

import csv
import json
import random
import unicodedata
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
    """Unpaired two-sample bootstrap 95% CI for mean(A) - mean(B)."""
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


def _paired_bootstrap_diff_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired within-stratum bootstrap 95% CI for mean(A_i - B_i) on identical words."""
    assert len(vals_a) == len(vals_b), "Paired bootstrap requires equal-length arrays"
    paired_diffs = [a - b for a, b in zip(vals_a, vals_b)]
    res = _bootstrap_ci(paired_diffs, n_boot=n_boot, seed=seed)
    return {
        "n_paired_words": res["n"],
        "diff": res["mean"],
        "ci95_low": res["ci95_low"],
        "ci95_high": res["ci95_high"],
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
    toks_per_char: list[float] = []
    toks_per_byte: list[float] = []
    chars_per_tok: list[float] = []
    word_lens: list[float] = []
    is_split: list[float] = []
    for w in words:
        w_nfc = unicodedata.normalize("NFC", w)
        toks = tokenizer_fn(w_nfc)
        k = max(len(toks), 1)
        lw = max(len(w_nfc), 1)
        lb = max(len(w_nfc.encode("utf-8")), 1)
        fertilities.append(float(k))
        toks_per_char.append(k / lw)
        toks_per_byte.append(k / lb)
        chars_per_tok.append(lw / k)
        word_lens.append(float(lw))
        is_split.append(1.0 if k >= 2 else 0.0)
    return {
        "n_entries": len(forms),
        "n_words": len(words),
        "word_char_length": _bootstrap_ci(word_lens, n_boot=n_boot, seed=seed + 3),
        "fertility": _bootstrap_ci(fertilities, n_boot=n_boot, seed=seed),
        "tokens_per_char": _bootstrap_ci(toks_per_char, n_boot=n_boot, seed=seed + 4),
        "tokens_per_byte": _bootstrap_ci(toks_per_byte, n_boot=n_boot, seed=seed + 5),
        "chars_per_token": _bootstrap_ci(chars_per_tok, n_boot=n_boot, seed=seed + 1),
        "fragmentation_rate": _bootstrap_ci(is_split, n_boot=n_boot, seed=seed + 2),
        "_raw_fertilities": fertilities,
        "_raw_tpc": toks_per_char,
        "_raw_tpb": toks_per_byte,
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
                clean = raw.strip("-.,;:()[]{} ")
                if clean and clean not in seen_moch:
                    seen_moch.add(clean)
                    moch_forms.append(clean)
        strata["mochica_lexicon"] = moch_forms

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
    all_raw_fert: dict[str, dict[str, list[float]]] = {}
    all_raw_tpc: dict[str, dict[str, list[float]]] = {}
    all_raw_tpb: dict[str, dict[str, list[float]]] = {}

    for tok_name, tok_fn in tokenizers.items():
        tok_out: dict[str, Any] = {
            "metadata": tok_meta[tok_name],
            "strata": {},
            "contrasts": {},
            "contrasts_tokens_per_char": {},
            "contrasts_tokens_per_byte": {},
        }
        raw_fert: dict[str, list[float]] = {}
        raw_tpc: dict[str, list[float]] = {}
        raw_tpb: dict[str, list[float]] = {}
        for s_name, forms in strata.items():
            res = _probe_stratum(forms, tok_fn, n_boot=n_boot, seed=seed)
            raw_fert[s_name] = res.pop("_raw_fertilities")
            raw_tpc[s_name] = res.pop("_raw_tpc")
            raw_tpb[s_name] = res.pop("_raw_tpb")
            tok_out["strata"][s_name] = res

        all_raw_fert[tok_name] = raw_fert
        all_raw_tpc[tok_name] = raw_tpc
        all_raw_tpb[tok_name] = raw_tpb

        contrast_pairs = [
            ("sechura_native_minus_spanish_anchor", "sechura_native", "spanish_mc1790_anchor"),
            ("sechura_native_minus_loans", "sechura_native", "sechura_loans"),
            ("sechura_mc1790_native_minus_cholon_mc1790_native", "sechura_mc1790_native", "cholon_mc1790_native"),
            ("cholon_mc1790_native_minus_spanish_anchor", "cholon_mc1790_native", "spanish_mc1790_anchor"),
        ]
        for cname, a, b in contrast_pairs:
            if a in raw_fert and b in raw_fert:
                tok_out["contrasts"][cname] = _bootstrap_diff_ci(
                    raw_fert[a], raw_fert[b], n_boot=n_boot, seed=seed
                )
                tok_out["contrasts_tokens_per_char"][cname] = _bootstrap_diff_ci(
                    raw_tpc[a], raw_tpc[b], n_boot=n_boot, seed=seed
                )
                tok_out["contrasts_tokens_per_byte"][cname] = _bootstrap_diff_ci(
                    raw_tpb[a], raw_tpb[b], n_boot=n_boot, seed=seed
                )

        results_by_tok[tok_name] = tok_out

    # Paired within-stratum tokenizer comparisons (exact same words -> controls unit length)
    paired_tok_pairs = [
        ("quberta_minus_xlmr", "Llamacha/pos_quechua", "xlm-roberta-base"),
        ("quberta_minus_mt5", "Llamacha/pos_quechua", "google/mt5-base"),
        ("quberta_minus_o200k", "Llamacha/pos_quechua", "o200k_base"),
        ("o200k_minus_xlmr", "o200k_base", "xlm-roberta-base"),
    ]
    paired_within_stratum: dict[str, dict[str, Any]] = {}
    for s_name in [
        "spanish_mc1790_anchor",
        "sechura_loans",
        "sechura_native",
        "cholon_mc1790_native",
        "mochica_lexicon",
        "puquina_lexicon",
    ]:
        if s_name not in strata:
            continue
        paired_within_stratum[s_name] = {}
        for pname, t_a, t_b in paired_tok_pairs:
            paired_within_stratum[s_name][pname] = {
                "fertility": _paired_bootstrap_diff_ci(
                    all_raw_fert[t_a][s_name], all_raw_fert[t_b][s_name], n_boot=n_boot, seed=seed
                ),
                "tokens_per_char": _paired_bootstrap_diff_ci(
                    all_raw_tpc[t_a][s_name], all_raw_tpc[t_b][s_name], n_boot=n_boot, seed=seed
                ),
                "tokens_per_byte": _paired_bootstrap_diff_ci(
                    all_raw_tpb[t_a][s_name], all_raw_tpb[t_b][s_name], n_boot=n_boot, seed=seed
                ),
            }

    payload = {
        "probe_version": "3.0.0",
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": seed,
        "confidence_level": 0.95,
        "external_corpora": external_sources,
        "methodological_note": (
            "Zero-shot multi-family probe with paired within-stratum tokenizer bootstrap CIs "
            "and tokens/char length controls. Raw fertility across Puquina roots, Mochica "
            "lexicon, and Sechura/Cholón colonial wordlists is NOT directly comparable due to "
            "unit-granularity and character-length differences. The Spanish anchor is a 1790 "
            "single-word gloss list (not a general modern Spanish corpus)."
        ),
        "tokenizers": results_by_tok,
        "paired_within_stratum": paired_within_stratum,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    res = run_probe()
    print(f"Saved v3.0.0 paired/length-controlled probe (n_boot={res['bootstrap_resamples']}) -> {OUT_JSON}")
    print("\n=== TOKENS/CHAR & WORD LENGTH (o200k_base vs XLM-R vs QuBERTa) ===")
    for s_name in ["spanish_mc1790_anchor", "sechura_native", "cholon_mc1790_native", "mochica_lexicon", "puquina_lexicon"]:
        if s_name not in res["tokenizers"]["o200k_base"]["strata"]:
            continue
        wl = res["tokenizers"]["o200k_base"]["strata"][s_name]["word_char_length"]
        t_o = res["tokenizers"]["o200k_base"]["strata"][s_name]["tokens_per_char"]
        t_x = res["tokenizers"]["xlm-roberta-base"]["strata"][s_name]["tokens_per_char"]
        t_q = res["tokenizers"]["Llamacha/pos_quechua"]["strata"][s_name]["tokens_per_char"]
        print(
            f"  {s_name:22s} | len={wl['mean']:.2f} | "
            f"o200k={t_o['mean']:.3f} [{t_o['ci95_low']:.3f},{t_o['ci95_high']:.3f}] | "
            f"XLM-R={t_x['mean']:.3f} [{t_x['ci95_low']:.3f},{t_x['ci95_high']:.3f}] | "
            f"QuBERTa={t_q['mean']:.3f} [{t_q['ci95_low']:.3f},{t_q['ci95_high']:.3f}]"
        )
    print("\n=== SECHURA NATIVE - SPANISH ANCHOR (tok/byte NFC) ===")
    for tok in ["o200k_base", "cl100k_base", "xlm-roberta-base", "google/mt5-base", "Llamacha/pos_quechua"]:
        db = res["tokenizers"][tok]["contrasts_tokens_per_byte"]["sechura_native_minus_spanish_anchor"]
        print(f"  {tok:22s}: d_tpb={db['diff']:+.4f} [{db['ci95_low']:+.4f}, {db['ci95_high']:+.4f}]")
    for s_name, pdict in res["paired_within_stratum"].items():
        pf = pdict["quberta_minus_xlmr"]["fertility"]
        pt = pdict["quberta_minus_xlmr"]["tokens_per_char"]
        print(
            f"  {s_name:22s} (n={pf['n_paired_words']:3d}): "
            f"d_fert={pf['diff']:+.3f} [{pf['ci95_low']:+.3f}, {pf['ci95_high']:+.3f}] | "
            f"d_tpc={pt['diff']:+.4f} [{pt['ci95_low']:+.4f}, {pt['ci95_high']:+.4f}]"
        )


if __name__ == "__main__":
    main()
