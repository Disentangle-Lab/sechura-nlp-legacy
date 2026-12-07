"""Pydantic v2 schema for the Sechura / Sec (sech1236) & Tallán comparative database.

Replicates the 12 core columns of cholon-nlp-legacy for cross-language pipeline parity:
    id, source, page, line, form_raw, form_norm, spanish, gloss,
    gloss_status, morph_seg, type, confidence

Extends with Sechura / comparative-specific columns:
    language, glottocode, tier, source_edition, historical_variant,
    urban_correction, urban_note, is_spanish_loan
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

UnitType = Literal["word", "phrase", "paradigm", "sentence"]
ConfidenceLevel = Literal["high", "medium", "low"]
GlossStatus = Literal["attested", "analysis"]
SourceId = Literal["martinez_companon_1790", "spruce_1863_urban_2015"]
SourceEdition = Literal["MC", "Spruce", "Urban"]
LanguageId = Literal["sechura", "colan", "catacaos"]
TierId = Literal["nivel_1_sechura", "nivel_2_tallan_comparative"]


class SechuraUnit(BaseModel):
    """A single traceable Sechura or Tallán (Colán/Catacaos) lexical unit."""

    # --- 12 core columns (parity with cholon-nlp-legacy) ---
    id: str = Field(..., description="Stable unique unit identifier, e.g. SEC-MC1790-0001")
    source: SourceId = Field(..., description="Primary source ID from config/sources_catalog.json")
    page: str = Field(..., description="Exact manuscript/journal page reference (e.g. 'Estampa IV', 'p.402')")
    line: int = Field(..., ge=1, description="Item or line index on the referenced page")
    form_raw: str = Field(..., min_length=1, description="Diplomatic transcription preserving original spelling and diacritics")
    form_norm: str = Field(..., min_length=1, description="Normalized form (orthography_rules v1.0.0)")
    spanish: str = Field(..., min_length=1, description="Original Spanish gloss from the source")
    gloss: str = Field(default="", description="English / comparative concept gloss")
    gloss_status: GlossStatus = Field(
        default="attested",
        description="Separates source-attested glosses ('attested') from inferred linguistic analysis ('analysis')",
    )
    morph_seg: str = Field(
        default="",
        description="Morpheme-segmented form if attested/verifiable; empty when unsegmented",
    )
    type: UnitType = Field(default="word", description="word | phrase | paradigm | sentence")
    confidence: ConfidenceLevel = Field(..., description="Paleographic/philological confidence: high | medium | low")

    # --- Sechura & Nivel 2 comparative extensions ---
    language: LanguageId = Field(..., description="sechura (Nivel 1) | colan | catacaos (Nivel 2)")
    glottocode: str = Field(..., description="Glottolog identifier: sech1236 | cola1238 | cata1293")
    tier: TierId = Field(..., description="nivel_1_sechura | nivel_2_tallan_comparative")
    source_edition: SourceEdition = Field(..., description="Editorial layer: MC | Spruce | Urban")
    historical_variant: str = Field(
        default="",
        description="Published historical variants or earlier misreadings (e.g. von Buchwald 1922, Jijón y Caamaño 1941)",
    )
    urban_correction: str = Field(
        default="",
        description="Critical manuscript correction from Urban (2015, Lexis, CC BY 4.0) or Urban (2019), if applicable",
    )
    urban_note: str = Field(
        default="",
        description="Philological citation/note with exact page reference for traceability",
    )
    is_spanish_loan: bool = Field(
        default=False,
        description="True when marked as a Spanish loanword in the primary source (e.g. parenthesized in MC 1790)",
    )

    @field_validator("form_raw", "form_norm", "spanish")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s


CSV_COLUMNS = [
    "id",
    "source",
    "page",
    "line",
    "form_raw",
    "form_norm",
    "spanish",
    "gloss",
    "gloss_status",
    "morph_seg",
    "type",
    "confidence",
    "language",
    "glottocode",
    "tier",
    "source_edition",
    "historical_variant",
    "urban_correction",
    "urban_note",
    "is_spanish_loan",
]
