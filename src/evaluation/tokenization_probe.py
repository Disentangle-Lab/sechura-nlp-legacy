"""Zero-shot tokenization fragmentation & fertility probe with 95% bootstrap CIs.

Methodological design:
  - Sechura (sech1236) has only 81 attested Nivel 1 entries (73 native, 8 Spanish loans).
    Training a subword tokenizer on 81 items is statistically meaningless.
  - Instead, this script probes pretrained multilingual/frontier tokenizers
    (`cl100k_base`, `o200k_base`) plus a character baseline (`char`) in zero-shot mode.
  - Every metric is reported with 95% percentile bootstrap confidence intervals
    (n_boot=2000, seed=42) — never bare point averages.
  - Strictly separates native forms from Spanish loans (Sechura: 73 native vs. 8 loans),
    includes Tallán comparative strata (Colán, Catacaos), a Spanish MC 1790 anchor,
    and a direct cross-language comparison with Cholón (`cholon-nlp-legacy`, both full
    corpus and matched MC 1790 43-item subset when locally available).
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Callable

import tiktoken

REPO_ROOT = Path(__file__).resolve().parents[2]
SECHURA_CSV = REPO_ROOT / "data" / "database" / "sechura_units.csv"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_probe_results.json"

DEFAULT_CHOLON_CSV_CANDIDATES = [
    REPO_ROOT.parent / "cholon-nlp-legacy" / "data" / "database" / "cholon_units.csv",
    Path(r"C:\Users\maria\.gemini\antigravity\scratch\cholon-nlp-legacy\data\database\cholon_units.csv"),
]


def _bootstrap_ci(
    values: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute sample mean and 95% percentile bootstrap CI."""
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
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }


def _bootstrap_diff_ci(
    group_a: list[float],
    group_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bootstrap 95% CI for difference in means (mean(A) - mean(B))."""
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
    """Split multi-word entries on whitespace so fertility is strictly tokens/word."""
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
    """Compute fertility, chars/token, and split-word rate with 95% bootstrap CIs."""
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


def _find_cholon_csv() -> Path | None:
    for p in DEFAULT_CHOLON_CSV_CANDIDATES:
        if p.exists():
            return p
    return None


def _load_strata() -> tuple[dict[str, list[str]], str | None]:
    with SECHURA_CSV.open("r", encoding="utf-8", newline="") as fin:
        sec_rows = list(csv.DictReader(fin))

    strata: dict[str, list[str]] = {
        "sechura_native": [],
        "sechura_loans": [],
        "sechura_mc1790_native": [],
        "sechura_spruce1863_native": [],
        "colan_native": [],
        "colan_loans": [],
        "catacaos_native": [],
        "catacaos_loans": [],
        "spanish_mc1790_anchor": [],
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
                # First Spanish headword before comma (e.g. "Pez, ó pescado" -> "pez")
                sp_word = r["spanish"].split(",")[0].strip().lower()
                strata["spanish_mc1790_anchor"].append(sp_word)

    cholon_csv = _find_cholon_csv()
    cholon_path_str: str | None = None
    if cholon_csv is not None:
        cholon_path_str = str(cholon_csv)
        strata["cholon_all_native"] = []
        strata["cholon_all_loans"] = []
        strata["cholon_mc1790_native"] = []
        with cholon_csv.open("r", encoding="utf-8", newline="") as fin:
            for r in csv.DictReader(fin):
                gloss_low = r.get("gloss", "").lower()
                raw = r.get("cholon_raw", "").strip()
                norm = r.get("cholon_norm", "").strip()
                is_loan = ("loan" in gloss_low) or (raw.startswith("(") and raw.endswith(")"))
                if is_loan:
                    strata["cholon_all_loans"].append(norm)
                else:
                    strata["cholon_all_native"].append(norm)
                    if r.get("source") == "martinez_companon_1790":
                        strata["cholon_mc1790_native"].append(norm)

    return strata, cholon_path_str


def run_probe(n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    strata, cholon_source = _load_strata()

    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    enc_o200k = tiktoken.get_encoding("o200k_base")

    tokenizers: dict[str, Callable[[str], list[Any]]] = {
        "o200k_base": enc_o200k.encode,
        "cl100k_base": enc_cl100k.encode,
        "char": list,
    }

    results_by_tok: dict[str, Any] = {}
    for tok_name, tok_fn in tokenizers.items():
        tok_out: dict[str, Any] = {"strata": {}, "contrasts": {}}
        raw_cache: dict[str, list[float]] = {}
        for s_name, forms in strata.items():
            res = _probe_stratum(forms, tok_fn, n_boot=n_boot, seed=seed)
            raw_cache[s_name] = res.pop("_raw_fertilities")
            tok_out["strata"][s_name] = res

        # Key scientific contrasts with 95% bootstrap CIs
        tok_out["contrasts"]["sechura_native_minus_loans"] = _bootstrap_diff_ci(
            raw_cache["sechura_native"], raw_cache["sechura_loans"], n_boot=n_boot, seed=seed
        )
        tok_out["contrasts"]["sechura_native_minus_spanish_anchor"] = _bootstrap_diff_ci(
            raw_cache["sechura_native"], raw_cache["spanish_mc1790_anchor"], n_boot=n_boot, seed=seed
        )
        if "cholon_mc1790_native" in raw_cache:
            tok_out["contrasts"]["sechura_mc1790_native_minus_cholon_mc1790_native"] = _bootstrap_diff_ci(
                raw_cache["sechura_mc1790_native"],
                raw_cache["cholon_mc1790_native"],
                n_boot=n_boot,
                seed=seed,
            )
        results_by_tok[tok_name] = tok_out

    payload = {
        "probe_version": "1.0.0",
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": seed,
        "confidence_level": 0.95,
        "cholon_comparison_source": cholon_source,
        "methodological_note": (
            "Zero-shot evaluation probe only (no tokenizer trained on Sechura). "
            "All metrics report 95% percentile bootstrap CIs to account for small-sample "
            "uncertainty (Sechura Nivel 1: n=73 native entries vs. n=8 Spanish loans)."
        ),
        "tokenizers": results_by_tok,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    res = run_probe()
    print(f"Saved zero-shot tokenization probe (n_boot={res['bootstrap_resamples']}) -> {OUT_JSON}")
    for tok in ["o200k_base", "cl100k_base"]:
        s = res["tokenizers"][tok]["strata"]
        print(f"\n=== {tok} ===")
        for k in [
            "spanish_mc1790_anchor",
            "sechura_loans",
            "sechura_native",
            "colan_native",
            "catacaos_native",
            "cholon_mc1790_native",
            "cholon_all_native",
        ]:
            if k in s:
                f = s[k]["fertility"]
                fr = s[k]["fragmentation_rate"]
                print(
                    f"  {k:24s} (n_entries={s[k]['n_entries']:3d}, n_words={s[k]['n_words']:3d}): "
                    f"fertility={f['mean']:.2f} [{f['ci95_low']:.2f}, {f['ci95_high']:.2f}] | "
                    f"split_rate={fr['mean']:.2f} [{fr['ci95_low']:.2f}, {fr['ci95_high']:.2f}]"
                )


if __name__ == "__main__":
    main()
