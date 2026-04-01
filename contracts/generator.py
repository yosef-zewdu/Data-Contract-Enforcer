"""ContractGenerator — profile JSONL data and generate Bitol YAML contracts + dbt schema.yml."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file into a list of dicts. Raises FileNotFoundError if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    records: list[dict] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------


def flatten_for_profile(records: list[dict]) -> pd.DataFrame:
    """
    Flatten nested JSONL to a flat DataFrame for profiling.

    - Arrays of dicts (e.g. extracted_facts[]) are exploded to one row per item,
      prefixing nested field names with the array name (e.g. fact_confidence).
    - Uniform shallow scalar dicts are inlined as {key}_{subkey} columns.
      A dict field is considered "uniform" only when every record uses the exact
      same set of top-level keys AND all values are non-container scalars.
      This correctly flattens token_count:{input,output} while leaving
      payload (40+ varying event-specific schemas) and metadata (inconsistent
      extra keys) as object-typed columns.
    - Complex dicts, scalar lists, and empty lists are kept as-is.
    """
    if not records:
        return pd.DataFrame()

    # Pre-scan: determine which dict fields are uniform and shallow across all records
    flattenable = _uniform_shallow_dict_fields(records)

    rows: list[dict] = []
    for record in records:
        scalar: dict[str, Any] = {}
        arrays: dict[str, list] = {}
        for key, value in record.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                arrays[key] = value
            elif isinstance(value, dict) and key in flattenable:
                for sub_key, sub_val in value.items():
                    scalar[f"{key}_{sub_key}"] = sub_val
            else:
                scalar[key] = value

        if not arrays:
            rows.append(scalar)
        else:
            primary_key = next(iter(arrays))
            for item in arrays[primary_key]:
                row = dict(scalar)
                prefix = _array_prefix(primary_key)
                for k, v in item.items():
                    row[f"{prefix}{k}"] = v
                for other_key, other_val in arrays.items():
                    if other_key != primary_key:
                        row[other_key] = other_val
                rows.append(row)

    return pd.DataFrame(rows)


def _uniform_shallow_dict_fields(records: list[dict]) -> set[str]:
    """
    Return the set of top-level dict fields that are safe to flatten inline.
    A field qualifies only when:
      1. Every record that contains it uses exactly the same top-level keys, AND
      2. All values in those dicts are non-container scalars (no nested dicts/lists).
    """
    field_key_sets: dict[str, set[frozenset]] = {}
    field_shallow: dict[str, bool] = {}

    for record in records:
        for key, value in record.items():
            if not isinstance(value, dict):
                continue
            ks = frozenset(value.keys())
            field_key_sets.setdefault(key, set()).add(ks)
            if not all(not isinstance(v, (dict, list)) for v in value.values()):
                field_shallow[key] = False
            else:
                field_shallow.setdefault(key, True)

    return {
        field
        for field, key_sets in field_key_sets.items()
        if len(key_sets) == 1 and field_shallow.get(field, False)
    }


def _is_shallow_scalar_dict(d: dict) -> bool:
    """Return True if all dict values are non-container scalars (safe to inline)."""
    return bool(d) and all(not isinstance(v, (dict, list)) for v in d.values())


_IRREGULAR_PLURALS: dict[str, str] = {
    "entities": "entity",
    "entries": "entry",
    "categories": "category",
    "properties": "property",
    "queries": "query",
    "activities": "activity",
}


def _array_prefix(array_name: str) -> str:
    """
    Derive the column prefix for a nested array field.

    Convention: strip a trailing 's' from the array name to get the singular,
    then append '_'.  e.g. 'extracted_facts' → 'fact_', 'entities' → 'entity_'.
    Falls back to '{array_name}_' if the name doesn't end with 's'.
    """
    # Special-case the known Week 3 field
    if array_name == "extracted_facts":
        return "fact_"
    # Irregular plurals
    if array_name in _IRREGULAR_PLURALS:
        return f"{_IRREGULAR_PLURALS[array_name]}_"
    if array_name.endswith("s"):
        singular = array_name[:-1]
        return f"{singular}_"
    return f"{array_name}_"


# ---------------------------------------------------------------------------
# Column profiling
# ---------------------------------------------------------------------------


def profile_column(series: pd.Series, col_name: str) -> dict:
    """
    Compute structural + statistical profile for one column.

    Returns a dict with:
      name, dtype, null_fraction, cardinality, total_count, sample_values
    For numeric columns also adds:
      stats: {min, max, mean, p25, p50, p75, p95, p99, stddev}
    For list-value columns sets is_list: True, dtype: "array".
    """
    total = len(series)
    null_count = int(series.isna().sum())
    null_fraction = null_count / total if total > 0 else 0.0

    non_null = series.dropna()

    # Detect list-value columns (e.g. fact_entity_refs holds Python lists)
    if len(non_null) > 0 and isinstance(non_null.iloc[0], list):
        return {
            "name": col_name,
            "dtype": "array",
            "is_list": True,
            "null_fraction": null_fraction,
            "cardinality": len(non_null),
            "total_count": total,
            "sample_values": [],
        }

    # Detect dict-value columns (complex nested objects that were not flattened,
    # e.g. payload with varying event-type schemas, metadata with extra keys)
    if len(non_null) > 0 and isinstance(non_null.iloc[0], dict):
        return {
            "name": col_name,
            "dtype": "object",
            "is_dict": True,
            "null_fraction": null_fraction,
            "cardinality": len(non_null),
            "total_count": total,
            "sample_values": [],
        }

    # Some columns may contain unhashable types (dicts) — handle gracefully
    try:
        cardinality = int(non_null.nunique())
        sample_values = list(non_null.unique()[:5])
    except TypeError:
        cardinality = len(non_null)
        sample_values = []
    # Convert numpy scalars to Python natives for YAML serialisation
    sample_values = [_to_python(v) for v in sample_values]

    dtype_str = str(series.dtype)

    profile: dict[str, Any] = {
        "name": col_name,
        "dtype": dtype_str,
        "null_fraction": null_fraction,
        "cardinality": cardinality,
        "total_count": total,
        "sample_values": sample_values,
    }

    if pd.api.types.is_numeric_dtype(series):
        # Cast bool to int so numpy percentile works (bool subtraction is unsupported)
        numeric = pd.to_numeric(non_null.astype(int) if series.dtype == "bool" else non_null, errors="coerce").dropna()
        if len(numeric) > 0:
            profile["stats"] = {
                "min": _to_python(float(numeric.min())),
                "max": _to_python(float(numeric.max())),
                "mean": _to_python(float(numeric.mean())),
                "p25": _to_python(float(numeric.quantile(0.25))),
                "p50": _to_python(float(numeric.quantile(0.50))),
                "p75": _to_python(float(numeric.quantile(0.75))),
                "p95": _to_python(float(numeric.quantile(0.95))),
                "p99": _to_python(float(numeric.quantile(0.99))),
                "stddev": _to_python(float(numeric.std(ddof=1)) if len(numeric) > 1 else 0.0),
            }
        else:
            profile["stats"] = _empty_stats()
    return profile


def _empty_stats() -> dict:
    return {k: 0.0 for k in ("min", "max", "mean", "p25", "p50", "p75", "p95", "p99", "stddev")}


def _to_python(v: Any) -> Any:
    """Convert numpy scalar to a plain Python type."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ---------------------------------------------------------------------------
# Clause generation
# ---------------------------------------------------------------------------

_UUID_PATTERN = r"^[0-9a-f-]{36}$"
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)

_DTYPE_TO_CONTRACT_TYPE: dict[str, str] = {
    "float64": "number",
    "int64": "integer",
    "bool": "boolean",
    "object": "string",
}


def column_to_clause(profile: dict) -> dict:
    """
    Map a column profile to a Bitol contract clause.

    Rules applied (all applicable rules are combined):
      - is_list: True                 → type: array (early return)
      - null_fraction == 0.0          → required: true
      - dtype float64                 → type: number
      - dtype int64                   → type: integer
      - dtype bool                    → type: boolean
      - dtype object                  → type: string
      - name contains 'confidence'    → minimum: 0.0, maximum: 1.0
      - name ends with '_id'          → format: uuid, pattern: ^[0-9a-f-]{36}$
                                        + _unique: true if cardinality == total non-null
      - name ends with '_at'          → format: date-time
      - low-cardinality string (≤10)  → enum: [observed values]
    """
    # --- array columns (list-valued cells) ---
    if profile.get("is_list"):
        clause: dict[str, Any] = {"type": "array"}
        if profile.get("null_fraction", 1.0) == 0.0:
            clause["required"] = True
        return clause

    # --- object columns (complex nested dicts not flattened, e.g. payload) ---
    if profile.get("is_dict"):
        clause = {"type": "object"}
        if profile.get("null_fraction", 1.0) == 0.0:
            clause["required"] = True
        return clause

    name: str = profile["name"]
    dtype: str = profile["dtype"]
    null_fraction: float = profile["null_fraction"]
    cardinality: int = profile["cardinality"]
    total_count: int = profile.get("total_count", 0)
    sample_values: list = profile.get("sample_values", [])

    clause = {}

    # --- type mapping ---
    contract_type = _DTYPE_TO_CONTRACT_TYPE.get(dtype, "string")
    clause["type"] = contract_type

    # --- required ---
    if null_fraction == 0.0:
        clause["required"] = True

    # --- confidence range ---
    if "confidence" in name:
        clause["minimum"] = 0.0
        clause["maximum"] = 1.0

    # --- _id → uuid only when sample values actually match the UUID pattern ---
    if name.endswith("_id"):
        non_empty_samples = [str(v) for v in sample_values if v is not None and str(v)]
        if non_empty_samples and all(_UUID_RE.match(s) for s in non_empty_samples):
            clause["format"] = "uuid"
            clause["pattern"] = _UUID_PATTERN
            non_null_count = total_count * (1.0 - null_fraction)
            if non_null_count > 0 and cardinality >= non_null_count * 0.99:
                clause["_unique"] = True  # internal marker; stripped before YAML write

    # --- _at → date-time ---
    if name.endswith("_at"):
        clause["format"] = "date-time"

    # --- low-cardinality enum (string columns only, full sample coverage) ---
    if (
        contract_type == "string"
        and cardinality <= 10
        and cardinality > 0
        and len(sample_values) >= cardinality
    ):
        clause["enum"] = sorted(str(v) for v in sample_values)

    return clause


# ---------------------------------------------------------------------------
# Lineage injection
# ---------------------------------------------------------------------------


def inject_lineage(contract: dict, lineage_path: str) -> dict:
    """
    Load the latest lineage snapshot (last line of JSONL) and inject
    downstream_consumers[] into the contract's lineage section.

    If the lineage file is missing or unreadable, logs a warning and returns
    the contract unchanged.
    """
    try:
        records = load_jsonl(lineage_path)
    except FileNotFoundError:
        print(f"[WARNING] Lineage file not found: {lineage_path}. Skipping lineage injection.", file=sys.stderr)
        return contract

    if not records:
        return contract

    snapshot = records[-1]  # latest snapshot is the last line
    nodes: list[dict] = snapshot.get("nodes", [])
    edges: list[dict] = snapshot.get("edges", [])

    # Find nodes that consume the contracted table by following READS/CONSUMES edges
    # whose source is a node associated with the contract id.
    contract_id: str = contract.get("id", "")
    # Identify source node IDs that match the contract id
    source_node_ids = {
        n["node_id"]
        for n in nodes
        if contract_id in n.get("node_id", "") or contract_id in n.get("metadata", {}).get("path", "")
    }

    downstream_ids: list[str] = []
    for edge in edges:
        rel = edge.get("relationship", "")
        if rel in ("READS", "CONSUMES") and edge.get("source") in source_node_ids:
            downstream_ids.append(edge["target"])

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_downstream: list[str] = []
    for nid in downstream_ids:
        if nid not in seen:
            seen.add(nid)
            unique_downstream.append(nid)

    lineage = contract.setdefault("lineage", {})
    lineage.setdefault("upstream", [])
    lineage["downstream_consumers"] = unique_downstream
    # Also populate downstream list with structured entries for blast radius
    existing_downstream: list[dict] = lineage.get("downstream", [])
    existing_ids = {d.get("id") for d in existing_downstream}
    for nid in unique_downstream:
        if nid not in existing_ids:
            existing_downstream.append({"id": nid, "fields_consumed": [], "breaking_if_changed": []})
    lineage["downstream"] = existing_downstream

    return contract


# ---------------------------------------------------------------------------
# LLM annotation
# ---------------------------------------------------------------------------


def annotate_with_llm(contract: dict, ambiguous_columns: list[str]) -> dict:
    """
    For columns with ambiguous business meaning, invoke the configured LLM
    and append the response as llm_annotations in the contract.

    Supports LLM_PROVIDER=openrouter (via OPENROUTER_API_KEY + OPENROUTER_MODEL)
    or falls back to OpenAI directly. Gracefully skips if unavailable.
    """
    if not ambiguous_columns:
        return contract

    provider = os.getenv("LLM_PROVIDER", "openai").lower()

    try:
        from openai import OpenAI  # type: ignore

        if provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
            model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
            client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
            )
        else:
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            client = OpenAI()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARNING] LLM annotation skipped — client unavailable: {exc}", file=sys.stderr)
        return contract

    table_name = contract.get("id", "unknown_table")
    schema_section: dict = contract.get("schema", {})
    annotations: dict[str, str] = {}

    for col in ambiguous_columns:
        clause = schema_section.get(col, {})
        sample_vals = clause.get("sample_values", [])
        adjacent = [c for c in schema_section if c != col][:5]

        prompt = (
            f"Table: {table_name}\n"
            f"Column: {col}\n"
            f"Sample values: {sample_vals}\n"
            f"Adjacent columns: {adjacent}\n\n"
            "In one sentence, describe the business meaning of this column."
        )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            content = response.choices[0].message.content.strip()
            # Strip markdown artifacts (bold markers, backticks) from the annotation
            import re as _re
            content = _re.sub(r"\*+", "", content)
            content = _re.sub(r"`+", "", content)
            content = content.strip()
            annotations[col] = content
        except Exception as exc:  # noqa: BLE001
            print(f"[WARNING] LLM annotation failed for column '{col}': {exc}", file=sys.stderr)

    if annotations:
        contract["llm_annotations"] = annotations
    return contract


# ---------------------------------------------------------------------------
# dbt schema generation
# ---------------------------------------------------------------------------


def generate_dbt_schema(contract: dict) -> dict:
    """
    Produce a dbt schema.yml dict from a Bitol contract.

    Maps:
      required: true              → not_null test
      enum: [...]                 → accepted_values test
      _unique: true (uuid field)  → unique test
      minimum/maximum             → dbt_utils.expression_is_true range test
      format: date-time           → dbt_utils.expression_is_true cast test
    """
    contract_id = contract.get("id", "unknown")
    schema_section: dict = contract.get("schema", {})

    columns: list[dict] = []
    for col_name, clause in schema_section.items():
        col_entry: dict[str, Any] = {"name": col_name, "tests": []}

        if clause.get("required"):
            col_entry["tests"].append("not_null")

        if "enum" in clause:
            col_entry["tests"].append({"accepted_values": {"values": clause["enum"]}})

        # unique: only truly-unique identifier columns (not aggregate_id etc.)
        if clause.get("format") == "uuid" and clause.get("_unique"):
            col_entry["tests"].append("unique")

        # range: translate minimum/maximum to expression_is_true (dbt_utils)
        has_min = "minimum" in clause
        has_max = "maximum" in clause
        if has_min or has_max:
            parts = []
            if has_min:
                parts.append(f"{col_name} >= {clause['minimum']}")
            if has_max:
                parts.append(f"{col_name} <= {clause['maximum']}")
            col_entry["tests"].append({
                "dbt_utils.expression_is_true": {
                    "expression": " and ".join(parts),
                    "severity": "error",
                }
            })

        # date-time: verify the column is castable to timestamp
        if clause.get("format") == "date-time":
            col_entry["tests"].append({
                "dbt_utils.expression_is_true": {
                    "expression": f"try_cast({col_name} as timestamp) is not null",
                    "severity": "warn",
                }
            })

        columns.append(col_entry)

    return {
        "version": 2,
        "models": [
            {
                "name": contract_id,
                "columns": columns,
            }
        ],
    }


# ---------------------------------------------------------------------------
# Snapshot writing
# ---------------------------------------------------------------------------


def write_snapshot(contract: dict, contract_id: str, output_dir: str = "schema_snapshots") -> str:
    """
    Write a timestamped copy of the contract to
    schema_snapshots/{contract_id}/{YYYYMMDD_HHMMSS}.yaml.

    Returns the snapshot file path.
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snapshot_dir = Path(output_dir) / contract_id
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{ts}.yaml"
    with snapshot_path.open("w", encoding="utf-8") as fh:
        yaml.dump(contract, fh, allow_unicode=True, sort_keys=False)
    return str(snapshot_path)


# ---------------------------------------------------------------------------
# Contract assembly helpers
# ---------------------------------------------------------------------------


def _build_contract(
    contract_id: str,
    source_path: str,
    schema_section: dict,
    quality_checks: list[str],
) -> dict:
    """Assemble a full Bitol v3.0.0 contract dict."""
    return {
        "kind": "DataContract",
        "apiVersion": "v3.0.0",
        "id": contract_id,
        "info": {
            "title": contract_id.replace("-", " ").title(),
            "version": "1.0.0",
            "owner": "data-team",
            "description": f"Auto-generated contract for {source_path}",
        },
        "servers": {
            "local": {
                "type": "local",
                "path": source_path,
                "format": "jsonl",
            }
        },
        "schema": schema_section,
        "quality": {
            "type": "SodaChecks",
            "specification": {
                f"checks for {contract_id}": quality_checks,
            },
        },
        "lineage": {
            "upstream": [],
            "downstream": [],
        },
    }


def _build_quality_checks(schema_section: dict) -> list[str]:
    """Generate basic SodaChecks quality entries from the schema."""
    checks: list[str] = []
    for col, clause in schema_section.items():
        if clause.get("required"):
            checks.append(f"missing_count({col}) = 0")
        # duplicate_count only for _id fields that are truly unique identifiers
        # (aggregate_id, correlation_id etc. are shared across records and must not get this)
        if clause.get("format") == "uuid" and clause.get("_unique"):
            checks.append(f"duplicate_count({col}) = 0")
    return checks


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint for ContractGenerator.

    Usage:
        python contracts/generator.py \\
            --source <jsonl_path> \\
            --contract-id <id> \\
            --lineage <lineage_jsonl_path> \\
            --output generated_contracts/
    """
    parser = argparse.ArgumentParser(
        description="Generate a Bitol data contract from a JSONL source file."
    )
    parser.add_argument("--source", required=True, help="Path to the source JSONL file.")
    parser.add_argument("--contract-id", required=True, dest="contract_id", help="Unique contract identifier.")
    parser.add_argument("--lineage", default=None, help="Path to the lineage snapshots JSONL file.")
    parser.add_argument("--output", default="generated_contracts/", help="Output directory for generated files.")
    args = parser.parse_args(argv)

    # --- load source ---
    try:
        records = load_jsonl(args.source)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not records:
        print(f"ERROR: Source file is empty: {args.source}", file=sys.stderr)
        return 1

    # --- profile ---
    df = flatten_for_profile(records)
    schema_section: dict[str, Any] = {}
    for col in df.columns:
        profile = profile_column(df[col], col)
        clause = column_to_clause(profile)
        # Stash sample_values in clause for LLM annotation (removed before writing)
        clause["_sample_values"] = profile.get("sample_values", [])
        schema_section[col] = clause

    # --- identify ambiguous columns for LLM annotation ---
    ambiguous = [
        col
        for col, clause in schema_section.items()
        if clause.get("type") == "string"
        and not clause.get("enum")
        and not clause.get("format")
    ]

    # --- clean internal keys before contract assembly ---
    for clause in schema_section.values():
        clause.pop("_sample_values", None)

    # --- assemble contract (quality checks and dbt must read _unique before it is stripped) ---
    quality_checks = _build_quality_checks(schema_section)
    # Generate dbt schema NOW while _unique is still present in schema_section
    dbt_schema = generate_dbt_schema({"id": args.contract_id, "schema": schema_section})
    # Strip internal markers — contract YAML must not contain _unique
    for clause in schema_section.values():
        clause.pop("_unique", None)
    contract = _build_contract(args.contract_id, args.source, schema_section, quality_checks)

    # --- inject lineage ---
    if args.lineage:
        contract = inject_lineage(contract, args.lineage)

    # --- LLM annotation (best-effort) ---
    contract = annotate_with_llm(contract, ambiguous)

    # --- write outputs ---
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    contract_path = output_dir / f"{args.contract_id}.yaml"
    with contract_path.open("w", encoding="utf-8") as fh:
        yaml.dump(contract, fh, allow_unicode=True, sort_keys=False)
    print(f"Contract written to: {contract_path}")

    dbt_path = output_dir / f"{args.contract_id}_dbt.yml"
    with dbt_path.open("w", encoding="utf-8") as fh:
        yaml.dump(dbt_schema, fh, allow_unicode=True, sort_keys=False)
    print(f"dbt schema written to: {dbt_path}")

    # --- write snapshot ---
    snapshot_path = write_snapshot(contract, args.contract_id)
    print(f"Schema snapshot written to: {snapshot_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
