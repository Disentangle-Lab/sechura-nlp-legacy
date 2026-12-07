"""Corpus statistics & zero-shot evaluation-probe diagnostics for Sechura & Tallán.

Methodological note:
    With ~43–80 attested lexical entries, Sechura is far too small to train a
    meaningful subword tokenizer (BPE/Unigram). Instead, this module computes
    corpus coverage, Spanish-loan ratios, character-inventory diagnostics, and
    cross-lingual lexical similarity (Normalized Levenshtein Distance) across
    Sechura (Nivel 1), Colán, and Catacaos (Nivel 2) to support zero-shot
    evaluation / probing of pretrained multilingual models and tokenizers.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "sechura_units.csv"
OUT_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _normalized_similarity(a: str, b: str) -> float:
    m = max(len(a), len(b))
    if m == 0:
        return 1.0
    return 1.0 - (_levenshtein(a, b) / m)


def compute_stats() -> dict[str, Any]:
    with DB_CSV.open("r", encoding="utf-8", newline="") as fin:
        rows = list(csv.DictReader(fin))

    by_lang: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_source: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    for r in rows:
        by_lang[r["language"]].append(r)
        by_source[r["source"]] += 1
        by_tier[r["tier"]] += 1

    lang_summary: dict[str, Any] = {}
    for lang, items in by_lang.items():
        loans = sum(1 for x in items if str(x["is_spanish_loan"]).lower() in {"true", "1"})
        native_forms = [x["form_norm"] for x in items if str(x["is_spanish_loan"]).lower() not in {"true", "1"}]
        avg_len = sum(len(f) for f in native_forms) / len(native_forms) if native_forms else 0.0
        lang_summary[lang] = {
            "total_units": len(items),
            "native_units": len(native_forms),
            "spanish_loans": loans,
            "unique_norm_forms": len({x["form_norm"] for x in items}),
            "mean_native_char_length": round(avg_len, 2),
        }

    # Pairwise lexical similarity on non-loan MC 1790 parallel items
    mc_by_line: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in rows:
        if r["source"] == "martinez_companon_1790":
            mc_by_line[int(r["line"])][r["language"]] = r

    pairs = [("sechura", "colan"), ("sechura", "catacaos"), ("colan", "catacaos")]
    pairwise_sim: dict[str, Any] = {}
    for l1, l2 in pairs:
        sims = []
        for _, entry in sorted(mc_by_line.items()):
            if l1 in entry and l2 in entry:
                r1, r2 = entry[l1], entry[l2]
                loan1 = str(r1["is_spanish_loan"]).lower() in {"true", "1"}
                loan2 = str(r2["is_spanish_loan"]).lower() in {"true", "1"}
                if not loan1 and not loan2:
                    sims.append(_normalized_similarity(r1["form_norm"], r2["form_norm"]))
        pairwise_sim[f"{l1}_vs_{l2}"] = {
            "compared_native_pairs": len(sims),
            "mean_normalized_levenshtein_sim": round(sum(sims) / len(sims), 4) if sims else 0.0,
        }

    urban_corrected = sum(
        1 for r in rows if r["source"] == "spruce_1863_urban_2015" and r["urban_correction"].strip()
    )
    spruce_total = sum(1 for r in rows if r["source"] == "spruce_1863_urban_2015")

    stats = {
        "total_units": len(rows),
        "units_by_source": dict(by_source),
        "units_by_tier": dict(by_tier),
        "language_summary": lang_summary,
        "spruce_urban_summary": {
            "attested_entries": spruce_total,
            "unattested_ms_slots": 1,
            "entries_with_urban_correction_or_alt": urban_corrected,
        },
        "mc1790_native_lexical_similarity": pairwise_sim,
        "tokenization_policy": (
            "Evaluation probe only: 81 attested Sechura items (43 MC + 38 Spruce/Urban) are "
            "insufficient to train a statistically meaningful BPE/Unigram tokenizer. Use this "
            "corpus as a zero-shot/OOD probe for pretrained multilingual or Andean tokenizers and LLMs."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    stats = compute_stats()
    print(f"Computed corpus stats for {stats['total_units']} units -> {OUT_JSON}")


if __name__ == "__main__":
    main()
