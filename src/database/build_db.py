"""Build and validate the Sechura / Sec (sech1236) & Tallán comparative database (v0.2.0).

Produces:
  - data/database/sechura_units.csv
  - data/database/sechura_units.jsonl
  - data/database/sechura_corpus.sqlite

Verified primary sources (167 total attested units):
  1. Martínez Compañón (c. 1782–1790), Trujillo del Perú, Vol. II, Estampa IV:
     - Nivel 1: Sechura (sech1236) — 43 entries
     - Nivel 2: Colán (cola1238) — 43 entries; Catacaos (cata1293) — 43 entries
     Canonical transcription via Torero (2002: 206–212), linked to Cervantes Virtual facsimile.
  2. Richard Spruce (1863, Kew MS RSP/3/1) via Matthias Urban (2015, Lexis 39(2): 395–413,
     DOI: 10.18800/lexis.201502.005, CC BY 4.0):
     - Nivel 1: Sechura (sech1236) — 38 attested entries (+ 1 blank MS slot 'plantain' at line 20),
       100% verified directly against Apéndice A (pp. 409–411) and Apéndice B facsimile (pp. 412–413).
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.database.schema import CSV_COLUMNS, SechuraUnit
from src.normalize.orthography import SechuraOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = REPO_ROOT / "data" / "database"


# ---------------------------------------------------------------------------
# 1. Martínez Compañón (c. 1782–1790) — Estampa IV (43 Spanish words)
# Tuple: (line_no, spanish, english_gloss, sechura_raw, colan_raw, catacaos_raw)
# Source: Torero (2002: 206–212) reproducing Estampa IV, Vol. II (Public Domain)
# ---------------------------------------------------------------------------
MARTINEZ_COMPANON_1790_PARALLEL: list[tuple[int, str, str, str, str, str]] = [
    (1, "Dios", "God", "(dioós)", "(tioŝ)", "(thios)"),
    (2, "Hombre", "man", "succla", "yatâdlam", "aszat"),
    (3, "Muger", "woman", "cuctum", "pim", "pichim"),
    (4, "Alma", "soul", "(almacchi)", "(alma)", "(alma)"),
    (5, "Cuerpo", "body", "(cuerpocchi)", "(cuerpo)", "(cuerpo)"),
    (6, "Corazón", "heart", "chusiupurrma", "ñessinim", "ñiesiñichim"),
    (7, "Carne", "flesh/meat", "colt", "(carne)", "ccol"),
    (8, "Hueso", "bone", "ruño", "dladlapirâm", "lalapechen"),
    (9, "Padre", "father", "jàchi", "mam̂", "(pateri)"),
    (10, "Madre", "mother", "ñiña", "nûn", "nichim"),
    (11, "Hijo", "son", "ñosñi", "hicum̂", "icuchim"),
    (12, "Hija", "daughter", "ñosñi", "hicum̂", "icuchim capuc"),
    (13, "Hermano", "brother", "sicanñi", "puam̂", "puachim"),
    (14, "Hermana", "sister", "bapueñi", "purum̂", "puruchim"),
    (15, "Comer", "eat", "unuc", "aguâ", "aguachim"),
    (16, "Beber", "drink", "tutuc", "cûm", "conecuc"),
    (17, "Reír", "laugh", "busuc", "chañar", "chañac"),
    (18, "Llorar", "cry/weep", "nic", "ñâr", "ñaracñaquitutin"),
    (19, "Morir", "die", "lactuc", "dlacati", "lacatu"),
    (20, "Gozo", "joy", "otmuc", "chagasiñ", "(gozo)"),
    (21, "Dolor", "pain", "punuc", "masic", "masic"),
    (22, "Muerte", "death", "lactucno", "dlacati", "ynataclacatu"),
    (23, "Cielo", "sky/heaven", "cuchucyor", "cutûc-nap", "(cielo)"),
    (24, "Sol", "sun", "yòro", "turinap", "nap"),
    (25, "Luna", "moon", "ñangru", "nag", "nam"),
    (26, "Estrellas", "stars", "chùpchùp", "chupuchup", "(estrellas)"),
    (27, "Fuego", "fire", "morot", "huŷur", "guanararac"),
    (28, "Viento", "wind", "fic", "cuiat ñap", "vic"),
    (29, "Pájaro", "bird", "yaibab", "yaiau", "yeya"),
    (30, "Tierra", "earth/land", "loct", "dlurûm", "durum"),
    (31, "Animal", "animal", "(animblà)", "(animal)", "(animal)"),
    (32, "Árbol", "tree", "nusuchu", "(árbol)", "chiguasam"),
    (33, "Tronco", "trunk", "fucù", "tûcurâm", "tuccicàs"),
    (34, "Rama", "branch", "(rama)", "yabitiram", "yabique"),
    (35, "Flor", "flower", "(florac)", "(flor)", "alhuaca"),
    (36, "Fruto", "fruit", "(fruto)", "(fruto)", "(cosecham)"),
    (37, "Yerba", "herb/grass", "unñiòcòl", "aguacol", "taguacol"),
    (38, "Agua", "water", "tutù", "yûp", "yup"),
    (39, "Mar", "sea", "roro", "amum", "amaun"),
    (40, "Río", "river", "tulut", "yûp", "turuyup"),
    (41, "Olas", "waves", "caph", "llamas", "(olas)"),
    (42, "Lluvia", "rain", "purir", "nuĝ", "guayaquinum"),
    (43, "Pez, ó pescado", "fish", "jum", "llas", "llas"),
]


# ---------------------------------------------------------------------------
# 2. Richard Spruce (1863, Kew MS RSP/3/1) — Critical edition by Matthias Urban (2015)
#    Lexis 39(2): 395–413, DOI: 10.18800/lexis.201502.005 (CC BY 4.0)
#    Apéndice A (pp. 409–411) & Apéndice B manuscript facsimile (pp. 412–413).
#    Note: MS line 20 ('plantain') has no Sechura equivalent and is omitted as an attested form.
#
# Tuple: (ms_line, page, form_raw, spanish, gloss, unit_type, historical_variant,
#         urban_correction, urban_note, confidence, is_spanish_loan)
# ---------------------------------------------------------------------------
SPRUCE_1863_URBAN_2015: list[tuple[int, str, str, str, str, str, str, str, str, str, bool]] = [
    # --- Apéndice A, p. 409 (MS page 1, lines 1–19; MS page 2, line 21) ---
    (
        1, "p.409", "recla", "hombre", "man", "word",
        "VB 1918: recla; JC 1945: rekla; Rivet 1949: recla",
        "",
        "Urban (2015: 409, Apéndice A). Spruce MS col. 3 Mochica: <nofæn>.",
        "high", False,
    ),
    (
        2, "p.409", "cucatama", "mujer", "woman", "word",
        "VB 1918: cucutama?; JC 1945: kukutama; Rivet 1949: cucatama; Lehmann 1920: omitted",
        "cucatama (corrects VB cucutama? / JC kukutama)",
        "Urban (2015: 399, 402, 406, 409). Compare MC <cuctum>; Spruce MS col. 3 Mochica: <mecharræc>.",
        "high", False,
    ),
    (
        3, "p.409", "ñosma", "hijo o hija", "son or daughter", "word",
        "VB 1918: ñosma; JC 1945: ñosma; Rivet 1949: ños-ma",
        "",
        "Urban (2015: 402, 409). Compare MC <ñosñi>.",
        "high", False,
    ),
    (
        4, "p.409", "tono", "perro", "dog", "word",
        "VB 1918: tono; JC 1945: tono; Rivet 1949: tono",
        "",
        "Urban (2015: 409, Apéndice A).",
        "high", False,
    ),
    (
        5, "p.409", "kilkil", "halcón", "hawk", "word",
        "VB 1918 / JC 1945: kikil ('corazón'); Rivet 1949: kilkil ('Écoutez !' [misread as 'hark'])",
        "kilkil 'hawk' (corrects VB/JC kikil 'corazón' & Rivet 'Écoutez !')",
        "Urban (2015: 399–400, 409). Onomatopoeic bird call; sits in animal semantic cluster in MS.",
        "high", False,
    ),
    (
        6, "p.409", "kon’mpar", "serpiente", "serpent", "word",
        "VB 1918: konmpar ('culebra'); JC 1945: kommpar ('culebra'); Rivet 1949: kon'mpar",
        "kon’mpar (restores MS apostrophe omitted in VB konmpar / JC kommpar)",
        "Urban (2015: 406, 409). Apostrophe likely reflects weakly articulated vowel or phonetic feature.",
        "high", False,
    ),
    (
        7, "p.409", "ludac", "lagartija", "lizard", "word",
        "VB 1918: lutal; JC 1945: lutal; Rivet 1949: lutac",
        "ludac (corrects VB/JC lutal & Rivet lutac)",
        "Urban (2015: 409, Apéndice A; facsimile p. 412).",
        "high", False,
    ),
    (
        8, "p.409", "xuma", "pez, pescado", "fish", "word",
        "VB 1918: xuma; JC 1945: xuma; Rivet 1949: xuma",
        "",
        "Urban (2015: 402, 409). Compare MC <jum>.",
        "high", False,
    ),
    (
        9, "p.409", "teuma", "cabeza", "head", "word",
        "VB 1918: teuma; JC 1945: teuma; Rivet 1949: teuma",
        "",
        "Urban (2015: 409, Apéndice A). Spruce MS col. 3 Mochica: <falpæng>.",
        "high", False,
    ),
    (
        10, "p.409", "puesa", "estómago", "stomach", "word",
        "VB 1918: puesa; JC 1945: puesa; Rivet 1949: puesa",
        "",
        "Urban (2015: 409, Apéndice A).",
        "high", False,
    ),
    (
        11, "p.409", "lava", "pie", "foot", "word",
        "VB 1918: lava; JC 1945: lava; Rivet 1949: lava",
        "",
        "Urban (2015: 409, Apéndice A).",
        "high", False,
    ),
    (
        12, "p.409", "uchi", "ojo", "eye", "word",
        "VB 1918: uchi; JC 1945: uchi; Rivet 1949: uchi",
        "",
        "Urban (2015: 398, 409). Spruce MS col. 3 Mochica: <loch>.",
        "high", False,
    ),
    (
        13, "p.409", "chuna", "nariz", "nose", "word",
        "VB 1918: chuna; JC 1945: chuna; Rivet 1949: chuna",
        "",
        "Urban (2015: 409, Apéndice A).",
        "high", False,
    ),
    (
        14, "p.409", "collo", "boca", "mouth", "word",
        "VB 1918: collo; JC 1945: kollo; Rivet 1949: collo",
        "",
        "Urban (2015: 398, 409). Spruce MS col. 3 Mochica: <sap>.",
        "high", False,
    ),
    (
        15, "p.409", "tapa", "oído", "hearing", "word",
        "VB 1918 / JC 1945: tapa ('arenque' [misread as 'herring']); Rivet 1949: tapa ('Ouïe')",
        "gloss 'hearing' / 'oído' (corrects VB/JC 'arenque'); alt. reading <fapa>",
        "Urban (2015: 399–400 n.6, 409). Sits in body-part cluster; Spruce likely influenced by Sp. oído.",
        "medium", False,
    ),
    (
        16, "p.409", "xoto", "agua", "water", "word",
        "VB 1918: xoto; JC 1945: xoto; Rivet 1949: xoto",
        "",
        "Urban (2015: 402, 409). Compare MC <tutù>.",
        "high", False,
    ),
    (
        17, "p.409", "yura", "luz (o ligero?)", "light", "word",
        "VB 1918: yura ('luz'); JC 1945: yura ('luz'); Rivet 1949: yura ('Lumière')",
        "",
        "Urban (2015: 402 n.7, 409). Rivet (1949: 7–8) & Torero (1986: 542) compare with MC <yòro> 'sol'.",
        "high", False,
    ),
    (
        18, "p.409", "llumash", "maíz", "maize", "word",
        "VB 1918: lumash; JC 1945: lumash; Rivet 1949: llumash",
        "llumash (corrects VB/JC lumash and restores MS position before sweet potatoe)",
        "Urban (2015: 400, 409). VB and JC misplaced 'maíz' between 'algodón' and 'diablo'.",
        "high", False,
    ),
    (
        19, "p.409", "chapru", "camote", "sweet potatoe", "word",
        "VB 1918: chepru; JC 1945: chepru; Rivet 1949: chapru",
        "chapru (corrects VB/JC chepru)",
        "Urban (2015: 409, Apéndice A; facsimile p. 413).",
        "high", False,
    ),
    # MS line 20: 'plantain' — blank in Spruce MS (no Sechura equivalent; Urban 2015: 398, 409).
    (
        21, "p.409", "yuvirma", "calle, camino", "road", "word",
        "VB 1918: yuverma; JC 1945: yuvuma; Rivet 1949: yuvirma",
        "yuvirma (corrects VB yuverma / JC yuvuma)",
        "Urban (2015: 409, Apéndice A; facsimile p. 413).",
        "high", False,
    ),
    # --- Apéndice A, p. 410 (MS page 2, lines 22–32) ---
    (
        22, "p.410", "xoroc tima", "¡ven acá!", "come here!", "phrase",
        "VB 1918: xoroc tema; JC 1945: xorok tema; Rivet 1949: xoroc tema",
        "xoroc tima (alt. xoroc tema; corrects JC xorok tema & restores order before 'be quiet!')",
        "Urban (2015: 400, 410). If <xoroc tima> is correct, <i> lacks its dot in MS.",
        "medium", False,
    ),
    (
        23, "p.410", "neshi", "¡cállate!", "be quiet!", "word",
        "VB 1918: neshi! ('quieto'); JC 1945: neshi ('quieto'); Rivet 1949: neshi ('Être tranquille')",
        "gloss 'be quiet!' / '¡cállate!' (MS originally 'being quite', -ing crossed out)",
        "Urban (2015: 400, 410 n.a). VB and JC inverted order with 'come here!'.",
        "high", False,
    ),
    (
        24, "p.410", "uchan", "¡Acompáñame!", "come along", "word",
        "VB 1918: uchan ('vamos!'); JC 1945: uchan ('vamos!'); Rivet 1949: uchan ('Marche !')",
        "alt. reading <uchau>",
        "Urban (2015: 410, Apéndice A).",
        "medium", False,
    ),
    (
        25, "p.410", "shushca", "no", "no", "word",
        "VB 1918: shushca; JC 1945: shushka; Rivet 1949: shushca",
        "",
        "Urban (2015: 410, Apéndice A).",
        "high", False,
    ),
    (
        26, "p.410", "yé", "sí", "yes", "word",
        "VB 1918: ya; JC 1945: ya; Rivet 1949: yé",
        "yé (corrects VB/JC ya)",
        "Urban (2015: 410, Apéndice A; facsimile p. 413).",
        "high", False,
    ),
    (
        27, "p.410", "roncho", "pavo, gavilán", "turkey, buzzard", "word",
        "VB 1918: rancho ('gallinazo'); JC 1945: rancho ('gallinazo'); Rivet 1949: roncho ('Vautour')",
        "roncho (corrects VB/JC rancho; likely Spanish carancho intrusion)",
        "Urban (2015: 404, 410). Urban p. 404 flags probable intrusion from South American Spanish carancho (Caracara cheriway).",
        "medium", True,
    ),
    (
        28, "p.410", "coyu roro", "playa", "beach", "phrase",
        "VB 1918: coya roro; JC 1945: koya roro; Rivet 1949: coyu roro",
        "coyu roro (corrects VB coya roro / JC koya roro)",
        "Urban (2015: 402 n.7, 410). Contains <roro>, matching MC <roro> 'mar'.",
        "high", False,
    ),
    (
        29, "p.410", "sono", "algodón", "cotton", "word",
        "VB 1918: sono?; JC 1945: sono; Rivet 1949: sono",
        "alt. reading <suno>",
        "Urban (2015: 410, Apéndice A).",
        "medium", False,
    ),
    (
        30, "p.410", "ñash", "diablo", "devil", "word",
        "VB 1918: nash; JC 1945: nash; Rivet 1949: ñash",
        "ñash (restores tilde omitted in VB/JC nash)",
        "Urban (2015: 410, Apéndice A; facsimile p. 413).",
        "high", False,
    ),
    (
        31, "p.410", "amatioo", "buenos días!", "goodday", "word",
        "VB 1918: amativo; JC 1945: amativo; Rivet 1949: amatios",
        "amatioo (corrects VB/JC amativo; Rivet amatios also plausible, cf. Sp. Dios)",
        "Urban (2015: 410). Dot of <i> shifted right; last two letters could also be <v> or <u>; Rivet's <amatios> could contain Spanish Dios.",
        "low", False,
    ),
    (
        32, "p.410", "ubruncuma", "¿cómo está?", "how are you", "sentence",
        "VB 1918: Ubrun cuna? ('Cómo están Uds.?'); JC 1945: abrunkuna?; Rivet 1949: ubrun-cuma",
        "ubruncuma (corrects VB Ubrun cuna? / JC abrunkuna?)",
        "Urban (2015: 410, Apéndice A; facsimile p. 413).",
        "high", False,
    ),
    # --- Apéndice A, p. 411 (MS page 2, lines 33–35 + vertical margin lines 36–39) ---
    (
        33, "p.411", "re", "cara", "face", "word",
        "VB 1918: ré ('cara'); JC 1945: ré ('casa' [mistranslation]); Lehmann 1920: re; Rivet 1949: re",
        "re 'cara' (corrects JC 1945 mistranslation 'casa' and VB/JC acute accent)",
        "Urban (2015: 399, 401, 411). JC's 'casa' error proves reliance on VB's Spanish copy rather than Spruce's English original.",
        "high", False,
    ),
    (
        34, "p.411", "taholma", "mar", "sea", "word",
        "VB 1918: taholma; JC 1945: tahohna; Rivet 1949: taholma",
        "taholma (corrects JC tahohna)",
        "Urban (2015: 402, 411). Compare MC <roro> 'mar'.",
        "high", False,
    ),
    (
        35, "p.411", "pillacala", "olla", "pot", "word",
        "VB 1918: pillacala; JC 1945: pillakala; Rivet 1949: pillacala",
        "",
        "Urban (2015: 411, Apéndice A).",
        "high", False,
    ),
    (
        36, "p.411", "ratichma", "suegro", "father in law", "word",
        "VB 1918: zatchma?; JC 1945: zatchma; Rivet 1949: ratich-ma",
        "ratichma (corrects VB zatchma? / JC zatchma; alt. reading <rutichma>)",
        "Urban (2015: 398, 411). Written vertically in MS page 2 right margin (item 1 of 4).",
        "medium", False,
    ),
    (
        37, "p.411", "naminma", "suegra", "mother in law", "word",
        "VB 1918: naninma; JC 1945: naninma; Rivet 1949: namin-ma",
        "naminma (corrects VB/JC naninma)",
        "Urban (2015: 398, 411). Written vertically in MS page 2 margin; dot of <i> missing, possible apostrophe over left of second <m>.",
        "medium", False,
    ),
    (
        38, "p.411", "xamanmi recla", "donde está su esposo", "where is your husband", "sentence",
        "VB 1918: xamanmi recla; JC 1945: xananmi rekla; Rivet 1949: xamanmirecla",
        "xamanmi recla (corrects JC xananmi rekla)",
        "Urban (2015: 398, 411). Written vertically in MS page 2 margin; contains <recla> 'man/husband'.",
        "high", False,
    ),
    (
        39, "p.411", "cha", "aquí está", "here it is", "phrase",
        "VB 1918: cha; JC 1945: cha; Rivet 1949: cha",
        "",
        "Urban (2015: 398, 411). Written vertically in MS page 2 margin; not an answer to 'where is your husband' because Spruce uses neuter 'it'.",
        "high", False,
    ),
]


def _is_loan(raw: str) -> bool:
    s = raw.strip()
    return s.startswith("(") and s.endswith(")")


def _unit_type(form_norm: str) -> str:
    return "phrase" if " " in form_norm else "word"


def build_units() -> list[SechuraUnit]:
    """Assemble and validate all Nivel 1 (Sechura) + Nivel 2 (Colán/Catacaos) units."""
    normalizer = SechuraOrthographyNormalizer()
    units: list[SechuraUnit] = []

    lang_specs = [
        ("sechura", "SEC", "sech1236", "nivel_1_sechura"),
        ("colan", "COL", "cola1238", "nivel_2_tallan_comparative"),
        ("catacaos", "CAT", "cata1293", "nivel_2_tallan_comparative"),
    ]

    for line_no, spanish, en_gloss, sec_raw, col_raw, cat_raw in MARTINEZ_COMPANON_1790_PARALLEL:
        raw_by_lang = {
            "sechura": sec_raw,
            "colan": col_raw,
            "catacaos": cat_raw,
        }
        for lang, prefix, glottocode, tier in lang_specs:
            raw = raw_by_lang[lang]
            loan = _is_loan(raw)
            norm = normalizer.normalize(raw, source_system="martinez_companon_1790")
            gloss = f"{en_gloss} (Spanish loan)" if loan else en_gloss
            units.append(
                SechuraUnit(
                    id=f"{prefix}-MC1790-{line_no:04d}",
                    source="martinez_companon_1790",
                    page="Estampa IV",
                    line=line_no,
                    form_raw=raw,
                    form_norm=norm,
                    spanish=spanish,
                    gloss=gloss,
                    gloss_status="attested",
                    morph_seg="",
                    type=_unit_type(norm),
                    confidence="high",
                    language=lang,
                    glottocode=glottocode,
                    tier=tier,
                    source_edition="MC",
                    historical_variant="",
                    urban_correction="",
                    urban_note="Torero (2002: 206–212) reproducing Martínez Compañón (c. 1790) Estampa IV",
                    is_spanish_loan=loan,
                )
            )

    for (
        ms_line,
        page,
        form_raw,
        spanish,
        en_gloss,
        u_type,
        hist_var,
        urban_corr,
        urban_note,
        confidence,
        is_loan,
    ) in SPRUCE_1863_URBAN_2015:
        norm = normalizer.normalize(form_raw, source_system="spruce_1863")
        units.append(
            SechuraUnit(
                id=f"SEC-SPRUCE1863-{ms_line:04d}",
                source="spruce_1863_urban_2015",
                page=page,
                line=ms_line,
                form_raw=form_raw,
                form_norm=norm,
                spanish=spanish,
                gloss=en_gloss,
                gloss_status="attested",
                morph_seg="",
                type=u_type,
                confidence=confidence,
                language="sechura",
                glottocode="sech1236",
                tier="nivel_1_sechura",
                source_edition="Urban" if urban_corr else "Spruce",
                historical_variant=hist_var,
                urban_correction=urban_corr,
                urban_note=urban_note,
                is_spanish_loan=is_loan,
            )
        )

    return units


def write_database(units: list[SechuraUnit]) -> dict[str, Any]:
    """Write CSV, JSONL, and SQLite outputs under data/database/."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DB_DIR / "sechura_units.csv"
    jsonl_path = DB_DIR / "sechura_units.jsonl"
    sqlite_path = DB_DIR / "sechura_corpus.sqlite"

    rows = [u.model_dump() for u in units]

    with csv_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE units (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                page TEXT NOT NULL,
                line INTEGER NOT NULL,
                form_raw TEXT NOT NULL,
                form_norm TEXT NOT NULL,
                spanish TEXT NOT NULL,
                gloss TEXT,
                gloss_status TEXT NOT NULL,
                morph_seg TEXT,
                type TEXT NOT NULL,
                confidence TEXT NOT NULL,
                language TEXT NOT NULL,
                glottocode TEXT NOT NULL,
                tier TEXT NOT NULL,
                source_edition TEXT NOT NULL,
                historical_variant TEXT,
                urban_correction TEXT,
                urban_note TEXT,
                is_spanish_loan INTEGER NOT NULL
            )
            """
        )
        placeholders = ", ".join(["?"] * len(CSV_COLUMNS))
        cur.executemany(
            f"INSERT INTO units ({', '.join(CSV_COLUMNS)}) VALUES ({placeholders})",
            [
                tuple(int(r[c]) if c == "is_spanish_loan" else r[c] for c in CSV_COLUMNS)
                for r in rows
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "total_units": len(units),
        "csv": str(csv_path),
        "jsonl": str(jsonl_path),
        "sqlite": str(sqlite_path),
    }


def main() -> None:
    units = build_units()
    summary = write_database(units)
    print(f"Built Sechura/Tallán database: {summary['total_units']} units")


if __name__ == "__main__":
    main()
