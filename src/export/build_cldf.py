"""Export the Sechura & Tallán lexical database to CLDF Wordlist format.

Produces a standards-compliant CLDF 1.0 Wordlist under ``data/cldf/``:
  - Wordlist-metadata.json (CSVW + CLDF conformsTo metadata)
  - languages.csv          (Sechura sech1236, Colán cola1238, Catacaos cata1293)
  - parameters.csv         (unique concepts from Spanish/English glosses)
  - forms.csv              (every attested lexical form with Value, Form, Source, Comment, and Sechura extensions)
  - sources.bib            (BibTeX references for Martínez Compañón, Torero 2002, Spruce 1864, Urban 2015)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "sechura_units.csv"
CATALOG_JSON = REPO_ROOT / "config" / "sources_catalog.json"
CLDF_DIR = REPO_ROOT / "data" / "cldf"


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "concept"


def build_cldf() -> dict[str, Any]:
    """Generate CLDF Wordlist tables, CSVW metadata, and BibTeX sources."""
    CLDF_DIR.mkdir(parents=True, exist_ok=True)

    with CATALOG_JSON.open("r", encoding="utf-8") as fin:
        catalog = json.load(fin)

    with DB_CSV.open("r", encoding="utf-8", newline="") as fin:
        units = list(csv.DictReader(fin))

    # 1. languages.csv
    lang_rows = []
    for lang_id, info in catalog["languages"].items():
        lang_rows.append(
            {
                "ID": lang_id,
                "Name": info["name"],
                "Glottocode": info["glottocode"],
                "ISO639P3code": info.get("iso_639_3") or "",
                "Macroarea": "South America",
                "Latitude": info["latitude"],
                "Longitude": info["longitude"],
                "Family": info["family"],
                "Tier": info["tier"],
            }
        )

    with (CLDF_DIR / "languages.csv").open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "ID",
                "Name",
                "Glottocode",
                "ISO639P3code",
                "Macroarea",
                "Latitude",
                "Longitude",
                "Family",
                "Tier",
            ],
        )
        writer.writeheader()
        writer.writerows(lang_rows)

    # 2. parameters.csv (concepts keyed by normalized base English gloss + Spanish gloss)
    param_map: dict[str, dict[str, str]] = {}
    for row in units:
        base_en = row["gloss"].replace(" (Spanish loan)", "").strip()
        key = base_en.lower()
        if key not in param_map:
            pid = f"c_{len(param_map) + 1:03d}_{_slugify(base_en)}"
            param_map[key] = {
                "ID": pid,
                "Name": base_en,
                "Description": row["spanish"],
                "Concepticon_ID": "",
                "Spanish_Gloss": row["spanish"],
            }

    with (CLDF_DIR / "parameters.csv").open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["ID", "Name", "Description", "Concepticon_ID", "Spanish_Gloss"],
        )
        writer.writeheader()
        writer.writerows(param_map.values())

    # 3. forms.csv
    source_bib_map = {
        "martinez_companon_1790": "MartinezCompanon1790[Estampa IV];Torero2002[206-212]",
        "spruce_1863_urban_2015": "Urban2015",
    }

    form_rows = []
    for row in units:
        base_en = row["gloss"].replace(" (Spanish loan)", "").strip()
        pid = param_map[base_en.lower()]["ID"]
        bib_ref = source_bib_map.get(row["source"], row["source"])
        if row["source"] == "spruce_1863_urban_2015" and row["page"]:
            bib_ref = f"Urban2015[{row['page']}]"

        form_rows.append(
            {
                "ID": row["id"],
                "Language_ID": row["language"],
                "Parameter_ID": pid,
                "Value": row["form_raw"],
                "Form": row["form_norm"],
                "Segments": "",
                "Comment": row["urban_note"],
                "Source": bib_ref,
                "Source_Edition": row["source_edition"],
                "Historical_Variant": row["historical_variant"],
                "Urban_Correction": row["urban_correction"],
                "Loan": "true" if str(row["is_spanish_loan"]).lower() in {"true", "1"} else "false",
                "Confidence": row["confidence"],
                "Tier": row["tier"],
            }
        )

    form_fields = [
        "ID",
        "Language_ID",
        "Parameter_ID",
        "Value",
        "Form",
        "Segments",
        "Comment",
        "Source",
        "Source_Edition",
        "Historical_Variant",
        "Urban_Correction",
        "Loan",
        "Confidence",
        "Tier",
    ]
    with (CLDF_DIR / "forms.csv").open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=form_fields)
        writer.writeheader()
        writer.writerows(form_rows)

    # 4. sources.bib
    bib_content = """@misc{MartinezCompanon1790,
  author = {Martínez Compañón, Baltasar Jaime},
  title = {Plan que contiene 43 vozes castellanas traducidas a las ocho lenguas que hablan los Yndios de la costa, sierras y montañas del Obispado de Trugillo del Perú},
  howpublished = {Trujillo del Perú, Vol. II, Estampa IV},
  year = {1790},
  note = {Compiled c. 1782--1790. Public Domain.}
}

@book{Torero2002,
  author = {Torero, Alfredo},
  title = {Idiomas de los Andes: Lingüística e historia},
  publisher = {IFEA / Editorial Horizonte},
  address = {Lima},
  year = {2002},
  pages = {206--212}
}

@article{Urban2015,
  author = {Urban, Matthias},
  title = {El vocabulario sechurano de Richard Spruce},
  journal = {Lexis},
  volume = {39},
  number = {2},
  pages = {395--413},
  year = {2015},
  doi = {10.18800/lexis.201502.005},
  note = {Open Access under CC BY 4.0; critical edition of Richard Spruce (1863) Kew MS RSP/3/1}
}

@article{VonBuchwald1918,
  author = {von Buchwald, Otto},
  title = {Migraciones sud-americanas},
  journal = {Boletín de la Sociedad Ecuatoriana de Estudios Históricos Americanos},
  volume = {1},
  number = {3},
  pages = {227--236},
  year = {1918}
}

@book{JijonYCaamano1945,
  author = {Jijón y Caamaño, Jacinto},
  title = {El Ecuador interandino y occidental antes de la conquista castellana},
  volume = {IV},
  publisher = {Editorial Ecuatoriana},
  address = {Quito},
  year = {1945},
  pages = {755--756}
}

@article{Rivet1949,
  author = {Rivet, Paul},
  title = {Les langues de l'ancien diocèse de Trujillo},
  journal = {Journal de la Société des Américanistes de Paris},
  volume = {38},
  pages = {1--51},
  year = {1949}
}
"""
    (CLDF_DIR / "sources.bib").write_text(bib_content, encoding="utf-8")

    # 5. Wordlist-metadata.json (CLDF 1.0 / CSVW)
    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#Wordlist",
        "dc:title": "Sechura / Sec (sech1236) & Tallán Comparative Wordlist (Nivel 1 + Nivel 2)",
        "dc:license": "https://creativecommons.org/licenses/by/4.0/",
        "dc:source": "sources.bib",
        "dialect": {"encoding": "utf-8", "header": True},
        "tables": [
            {
                "url": "forms.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id", "required": True},
                        {"name": "Language_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference", "required": True},
                        {"name": "Parameter_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference", "required": True},
                        {"name": "Value", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#value", "required": True},
                        {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form", "required": True},
                        {"name": "Segments", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments", "separator": " "},
                        {"name": "Comment", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#comment"},
                        {"name": "Source", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#source", "separator": ";"},
                        {"name": "Source_Edition", "datatype": "string"},
                        {"name": "Historical_Variant", "datatype": "string"},
                        {"name": "Urban_Correction", "datatype": "string"},
                        {"name": "Loan", "datatype": "boolean"},
                        {"name": "Confidence", "datatype": "string"},
                        {"name": "Tier", "datatype": "string"},
                    ],
                    "primaryKey": ["ID"],
                    "foreignKeys": [
                        {
                            "columnReference": ["Language_ID"],
                            "reference": {"resource": "languages.csv", "columnReference": ["ID"]},
                        },
                        {
                            "columnReference": ["Parameter_ID"],
                            "reference": {"resource": "parameters.csv", "columnReference": ["ID"]},
                        },
                    ],
                },
            },
            {
                "url": "languages.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id", "required": True},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name", "required": True},
                        {"name": "Glottocode", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#glottocode"},
                        {"name": "ISO639P3code", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#iso639P3code"},
                        {"name": "Macroarea", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#macroarea"},
                        {"name": "Latitude", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#latitude", "datatype": "decimal"},
                        {"name": "Longitude", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#longitude", "datatype": "decimal"},
                        {"name": "Family", "datatype": "string"},
                        {"name": "Tier", "datatype": "string"},
                    ],
                    "primaryKey": ["ID"],
                },
            },
            {
                "url": "parameters.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id", "required": True},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name", "required": True},
                        {"name": "Description", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#description"},
                        {"name": "Concepticon_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#concepticonReference"},
                        {"name": "Spanish_Gloss", "datatype": "string"},
                    ],
                    "primaryKey": ["ID"],
                },
            },
        ],
    }

    meta_path = CLDF_DIR / "Wordlist-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "cldf_dir": str(CLDF_DIR),
        "languages": len(lang_rows),
        "parameters": len(param_map),
        "forms": len(form_rows),
    }


def main() -> None:
    res = build_cldf()
    print(
        f"Built CLDF Wordlist: {res['forms']} forms, "
        f"{res['parameters']} parameters, {res['languages']} languages"
    )


if __name__ == "__main__":
    main()
