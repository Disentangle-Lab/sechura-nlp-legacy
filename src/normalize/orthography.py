"""Versioned deterministic orthography normalizer for Sechura & Tallán sources."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "orthography_rules.v1.json"


class SechuraOrthographyNormalizer:
    """Apply versioned, conservative regex normalization rules per source system."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = Path(rules_path)
        with self.rules_path.open("r", encoding="utf-8") as fin:
            self.spec: dict[str, Any] = json.load(fin)
        self.version: str = self.spec["version"]
        self._pre = [(re.compile(r["pattern"]), r["replacement"]) for r in self.spec.get("global_pre_rules", [])]
        self._source = {
            src: [(re.compile(r["pattern"]), r["replacement"]) for r in rules]
            for src, rules in self.spec.get("source_rules", {}).items()
        }
        self._post = [(re.compile(r["pattern"]), r["replacement"]) for r in self.spec.get("global_post_rules", [])]

    def normalize(self, text: str, source_system: str = "martinez_companon_1790") -> str:
        """Return a normalized lowercase form while preserving source_raw externally."""
        s = unicodedata.normalize("NFC", text.strip()).lower()
        for pat, rep in self._pre:
            s = pat.sub(rep, s)
        for pat, rep in self._source.get(source_system, []):
            s = pat.sub(rep, s)
        for pat, rep in self._post:
            s = pat.sub(rep, s)
        return s.strip()
