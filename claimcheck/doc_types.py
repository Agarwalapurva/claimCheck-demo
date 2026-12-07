"""Document types are configuration, not code.

Each YAML file in configs/doc_types/ names the schema to extract into and the
reference data/rules it needs. The pipeline (Weekends 2-4) looks the type up here,
so adding a second type (e.g. the offer-letter fallback) means adding a config file
and a rules module, not rewriting the pipeline.
"""
from pathlib import Path

import yaml
from pydantic import BaseModel

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "doc_types"


class DocType(BaseModel):
    name: str
    description: str
    schema_model: str          # dotted path, e.g. "claimcheck.schemas.Bill"
    reference_files: list[str] = []
    status: str = "active"     # "active" | "planned"


def load_doc_types(config_dir: Path = CONFIG_DIR) -> dict[str, DocType]:
    types = {}
    for path in sorted(config_dir.glob("*.yaml")):
        dt = DocType(**yaml.safe_load(path.read_text()))
        types[dt.name] = dt
    return types


def get_doc_type(name: str) -> DocType:
    types = load_doc_types()
    if name not in types:
        raise KeyError(f"Unknown doc type '{name}'. Known: {sorted(types)}")
    return types[name]
