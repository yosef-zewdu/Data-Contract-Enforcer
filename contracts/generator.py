"""
contracts/generator.py
======================
Stages 1–4 of the ContractGenerator.

Stage 1  Data loading and profiling
    load_jsonl(path)
    flatten_records(records, array_key=None)
    profile_column(series, col_name)

Stage 2  Profile to Bitol clause translation
    infer_type(dtype_str)
    column_to_clause(profile)
    build_contract(profiles, contract_id, source_path)

Stage 3  Lineage context injection
    inject_lineage_context(contract, lineage_path, registry_path, contract_id)

Stage 4  Write contract, snapshot, and dbt schema
    build_dbt_schema(contract)
    write_contract(contract, output_dir, contract_id)

CLI (matches CLAUDE.md exactly):
    python contracts/generator.py \\
      --source outputs/week3/extractions.jsonl \\
      --contract-id week3-document-refinery-extractions \\
      --lineage outputs/week4/lineage_snapshots.jsonl \\
      --registry contract_registry/subscriptions.yaml \\
      --output generated_contracts/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    import anthropic as _anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False



# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_native(v: Any) -> Any:
    """Convert numpy scalars and NaN to plain Python types safe for YAML."""
    if isinstance(v, float) and v != v:   # NaN
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _detect_array_key(records: list[dict]) -> str | None:
    """
    Identify the primary array-of-dicts field to flatten on.

    Samples the first 20 records. Returns the first field (in insertion order
    of the first record) that is a non-empty list-of-dicts in the majority
    of sampled records.  Returns None if no such field exists.
    """
    if not records:
        return None
    sample = records[: min(20, len(records))]
    counts: dict[str, int] = {}
    for r in sample:
        for k, v in r.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                counts[k] = counts.get(k, 0) + 1
    if not counts:
        return None
    max_count = max(counts.values())
    # When tied, prefer the key that appears first in the first record.
    for k in records[0]:
        if counts.get(k) == max_count:
            return k
    return next(iter(counts))


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Data loading and profiling
# ═════════════════════════════════════════════════════════════════════════════


def load_jsonl(path: str) -> list[dict]:
    """Read a JSONL file and return a list of dicts."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def flatten_records(records: list[dict], array_key: str | None = None) -> list[dict]:
    """
    Flatten nested JSONL records for profiling and contract generation.

    When array_key is None
        Records are returned unchanged.

    When array_key is set (e.g. 'extracted_facts' for week3)
        Each item in records[array_key] becomes its own output row.
        Parent-level fields are kept as-is.  Every field inside the array
        item is prefixed with "{array_key}_"
        (e.g. item field "confidence" → column "extracted_facts_confidence").

        This prefix is CRITICAL — the ValidationRunner uses the same prefixed
        names to match contract schema keys against actual data columns.
        See CLAUDE.md failure modes: "nested fields get array_key_ prefix.
        Contract keys must match."
    """
    if array_key is None:
        return records

    flat: list[dict] = []
    for r in records:
        parent = {k: v for k, v in r.items() if k != array_key}
        items: list[dict] = r.get(array_key) or []
        if not items:
            flat.append(parent)
            continue
        for item in items:
            row = dict(parent)
            for field, value in item.items():
                row[f"{array_key}_{field}"] = value
            flat.append(row)
    return flat


def profile_column(series: pd.Series, col_name: str) -> dict:
    """
    Compute a structural and statistical profile for one pandas Series.

    Always-present keys
        name               column name
        dtype              pandas dtype string (e.g. 'float64', 'object')
        null_fraction      fraction of null values, float 0.0–1.0
        cardinality_estimate  count of distinct non-null values
        sample_values      up to 5 unique non-null values as Python natives;
                           all unique values when cardinality_estimate ≤ 8
                           so the enum clause builder receives a complete list

    Additional key present only for numeric columns
        stats: {min, max, mean, std, p95, p99}
    """
    total = len(series)
    null_fraction = round(float(series.isna().mean()), 6) if total else 0.0
    non_null = series.dropna()

    # Cardinality — guard against unhashable column values (dicts / lists)
    try:
        cardinality = int(non_null.nunique())
    except TypeError:
        cardinality = len(non_null)

    # Sample values: collect all unique values for low-cardinality columns
    # (cardinality ≤ 8) so that enum clauses are built completely; cap at 5
    # for high-cardinality columns.
    try:
        all_unique = non_null.unique()
        cap = len(all_unique) if cardinality <= 8 else 5
        sample_values = [_to_native(v) for v in all_unique[:cap]]
    except TypeError:
        sample_values = []

    profile: dict[str, Any] = {
        "name":                 col_name,
        "dtype":                str(series.dtype),
        "null_fraction":        null_fraction,
        "cardinality_estimate": cardinality,
        "sample_values":        sample_values,
    }

    # Numeric stats — only for numeric columns with at least one non-null value
    if pd.api.types.is_numeric_dtype(series) and len(non_null) > 0:
        numeric = pd.to_numeric(non_null, errors="coerce").astype(float).dropna()
        if len(numeric) > 0:
            profile["stats"] = {
                "min":  _to_native(float(numeric.min())),
                "max":  _to_native(float(numeric.max())),
                "mean": _to_native(round(float(numeric.mean()), 6)),
                "std":  _to_native(
                    round(float(numeric.std(ddof=1)), 6) if len(numeric) > 1 else 0.0
                ),
                "p95":  _to_native(round(float(numeric.quantile(0.95)), 6)),
                "p99":  _to_native(round(float(numeric.quantile(0.99)), 6)),
            }

    return profile


# ─────────────────────────────────────────────────────────────────────────────
# Baseline write (generator-side, mirrors runner.py write_baseline)
# ─────────────────────────────────────────────────────────────────────────────

_GENERATOR_BASELINES_PATH = "schema_snapshots/baselines.json"


def _write_generator_baseline(
    profiles: list[dict],
    path: str = _GENERATOR_BASELINES_PATH,
) -> None:
    """
    Write mean/stddev per numeric column to schema_snapshots/baselines.json.

    No-op if the file already exists (baselines must never be overwritten by a
    violated run).  Called from main() after profiling clean data.
    """
    p = Path(path)
    if p.exists():
        return

    columns: dict[str, Any] = {}
    for prof in profiles:
        stats = prof.get("stats")
        if stats and stats.get("std") is not None:
            columns[prof["name"]] = {
                "mean":   stats["mean"],
                "stddev": stats["std"],
                "min":    stats["min"],
                "max":    stats["max"],
            }

    if not columns:
        return

    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "written_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload.update(columns)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Generator baseline written → {path} for {len(columns)} numeric columns")


# ─────────────────────────────────────────────────────────────────────────────
# LLM annotation for ambiguous columns
# ─────────────────────────────────────────────────────────────────────────────

def _is_ambiguous_column(profile: dict) -> bool:
    """
    Return True for string columns whose semantics cannot be inferred from
    name or cardinality alone — these are candidates for LLM annotation.

    Excluded: numeric types, UUID columns (_id suffix), timestamp columns
    (_at suffix), low-cardinality enums (cardinality ≤ 8), extraction_model.
    """
    col  = profile["name"]
    if profile["dtype"] != "object":
        return False
    if col.endswith("_id") or col.endswith("_at"):
        return False
    if "extraction_model" in col:
        return False
    if profile["cardinality_estimate"] <= 8:
        return False  # handled by enum rule
    return True


def llm_annotate_column(profile: dict) -> str | None:
    """
    Call Claude Haiku to produce a one-sentence semantic description for an
    ambiguous column.  Returns None when Anthropic is unavailable or the
    ANTHROPIC_API_KEY env var is absent.
    """
    if not _ANTHROPIC_AVAILABLE:
        return None
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        client = _anthropic.Anthropic(api_key=api_key)
        prompt = (
            "You are annotating a data contract schema. "
            "Given the column profile below, write exactly one sentence "
            "describing what this field likely contains and any data quality "
            "constraints that should apply.\n\n"
            f"Column name: {profile['name']}\n"
            f"dtype: {profile['dtype']}\n"
            f"null_fraction: {profile['null_fraction']}\n"
            f"cardinality: {profile['cardinality_estimate']}\n"
            f"sample_values: {profile['sample_values'][:3]}\n\n"
            "Respond with one sentence only."
        )
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except Exception as exc:  # noqa: BLE001
        print(f"  LLM annotation failed for {profile['name']}: {exc}", file=sys.stderr)
        return None


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Profile to Bitol clause translation
# ═════════════════════════════════════════════════════════════════════════════

_DTYPE_TO_BITOL: dict[str, str] = {
    "float64": "number",
    "float32": "number",
    "float16": "number",
    "int64":   "integer",
    "int32":   "integer",
    "int16":   "integer",
    "int8":    "integer",
    "uint64":  "integer",
    "uint32":  "integer",
    "uint16":  "integer",
    "uint8":   "integer",
    "bool":    "boolean",
}

# Canonical description for confidence fields — CLAUDE.md requires this exact text.
_CONFIDENCE_DESCRIPTION = (
    "Confidence score. MUST be float 0.0-1.0. "
    "BREAKING CHANGE if changed to 0-100 scale. "
    "Statistical drift check will catch scale change even if type check passes."
)


def infer_type(dtype_str: str) -> str:
    """
    Map a pandas dtype string to a Bitol schema type.

        float64 / float32  → number
        int64 / int32      → integer
        bool               → boolean
        object (default)   → string
    """
    return _DTYPE_TO_BITOL.get(dtype_str, "string")


def column_to_clause(profile: dict) -> dict:
    """
    Produce a Bitol schema clause dict from a column profile.

    Rules applied in order (all applicable rules are combined):

    1. column name contains 'confidence' AND inferred type is 'number'
          → minimum: 0.0, maximum: 1.0
          → description: canonical BREAKING CHANGE warning

    2. column name ends with '_id'
          → format: uuid

    3. column name ends with '_at'
          → format: date-time

    4. cardinality_estimate ≤ 8 AND inferred type is 'string'
          → enum: sample_values  (complete list for low-cardinality columns)

    5. null_fraction == 0.0
          → required: true
    """
    col_name   = profile["name"]
    bitol_type = infer_type(profile["dtype"])

    clause: dict[str, Any] = {"type": bitol_type}

    # Rule 1 — confidence range
    # Use the canonical 0.0-1.0 constraint when observed data is in range.
    # When violated data pushes values above 1.0, record the actual observed
    # max so schema_analyzer can detect the range change as BREAKING.
    if "confidence" in col_name and bitol_type == "number":
        clause["minimum"] = 0.0
        observed_max = profile.get("stats", {}).get("max")
        clause["maximum"] = float(observed_max) if (observed_max is not None and observed_max > 1.0) else 1.0
        clause["description"] = _CONFIDENCE_DESCRIPTION

    # Rule 2 — UUID identifier columns
    if col_name.endswith("_id"):
        clause["format"] = "uuid"

    # Rule 3 — ISO 8601 timestamp columns
    if col_name.endswith("_at"):
        clause["format"] = "date-time"

    # Rule 4a — named columns with known format patterns
    if "extraction_model" in col_name:
        clause["pattern"] = "^(claude|gpt|qwen|docling|week3)-"
        clause.pop("enum", None)
    elif col_name == "git_commit":
        # 40-char lowercase hex SHA — anything else breaks git log attribution
        clause["pattern"] = "^[0-9a-f]{40}$"
        clause.pop("enum", None)
    elif col_name == "event_type":
        # PascalCase required — format change breaks event-type grouping in the enforcer report
        clause["pattern"] = "^[A-Z][a-zA-Z]+$"
        clause.pop("enum", None)

    # Rule 4b — low-cardinality string → enum (skipped for extraction_model)
    elif (bitol_type == "string"
            and profile["cardinality_estimate"] <= 8
            and profile["sample_values"]):
        enum_vals = [v for v in profile["sample_values"] if v is not None]
        if enum_vals:
            clause["enum"] = enum_vals

    # Rule 5 — non-nullable → required
    if profile["null_fraction"] == 0.0:
        clause["required"] = True

    # Rule 5b — total_cost: must be non-negative (null silently defaults to 0.0,
    # masking runaway spend; minimum: 0.0 makes the range check enforce non-null intent)
    if col_name == "total_cost" and bitol_type == "number":
        clause["minimum"] = 0.0

    # Rule 6 — suspicious distribution: mean near boundary for numeric columns
    if bitol_type == "number":
        mean = profile.get("stats", {}).get("mean")
        if mean is not None and (mean > 0.99 or mean < 0.01):
            clause["distribution_warning"] = (
                f"Suspicious distribution: mean={mean:.4g} is near boundary "
                f"(>0.99 or <0.01). Verify scale is correct — possible 0/1 flag "
                f"or miscalibrated probability."
            )

    return clause


def build_contract(
    profiles:    list[dict],
    contract_id: str,
    source_path: str,
    *,
    n_records:   int = 0,
    array_key:   str | None = None,
) -> dict:
    """
    Assemble a full Bitol v3.0.0 contract dict from column profiles.

    Sections produced
        kind, apiVersion, id, info, servers, terms, schema, quality
        + a placeholder lineage section for stage 3.

    The schema section uses the flattened column names (matching the
    ValidationRunner's prefixed field names).  CLAUDE.md requires a
    minimum of 8 schema clauses; a warning is emitted by main() if this
    is not met.
    """
    parts     = contract_id.split("-")
    title     = contract_id.replace("-", " ").title()
    owner     = f"{parts[0]}-team" if parts[0].startswith("week") else "platform-team"
    table_name = parts[-1]   # last segment, e.g. "extractions", "events"

    # ── Schema section ───────────────────────────────────────────────────────
    schema: dict[str, Any] = {}
    for p in profiles:
        schema[p["name"]] = column_to_clause(p)

    # Mark the primary key as unique: first parent-level _id that is both
    # required and has a distinct value for every row.
    pk_col: str | None = None
    for p in profiles:
        col = p["name"]
        if (col.endswith("_id")
                and p["null_fraction"] == 0.0
                and n_records > 0
                and p["cardinality_estimate"] >= n_records):
            schema[col]["unique"] = True
            if pk_col is None:
                pk_col = col

    # Fallback: first required _id column even if not perfectly unique
    if pk_col is None:
        for p in profiles:
            if p["name"].endswith("_id") and p["null_fraction"] == 0.0:
                pk_col = p["name"]
                break

    # ── SodaChecks quality section ───────────────────────────────────────────
    soda_checks: list[str] = []
    if pk_col:
        soda_checks.append(f"missing_count({pk_col}) = 0")
        soda_checks.append(f"duplicate_count({pk_col}) = 0")
    soda_checks.append("row_count >= 1")

    # ── Contract assembly ────────────────────────────────────────────────────
    has_confidence = any("confidence" in p["name"] for p in profiles)

    array_note = (
        f"Schema reflects records flattened on the '{array_key}' array field. "
        f"Column names prefixed '{array_key}_' correspond to nested item fields."
        if array_key
        else "One record per row."
    )

    return {
        "kind":       "DataContract",
        "apiVersion": "v3.0.0",
        "id":         contract_id,
        "info": {
            "title":       title,
            "version":     "1.0.0",
            "owner":       owner,
            "description": f"Auto-generated contract for {contract_id}. {array_note}",
        },
        "servers": {
            "local": {
                "type":   "local",
                "path":   str(source_path),
                "format": "jsonl",
            }
        },
        "terms": {
            "usage": "Internal inter-system data contract.",
            "limitations": (
                "confidence must remain in 0.0-1.0 float range."
                if has_confidence
                else "Field types and formats must not change without a contract version bump."
            ),
        },
        "schema": schema,
        "quality": {
            "type": "SodaChecks",
            "specification": {
                f"checks for {table_name}": soda_checks,
            },
        },
        # Placeholder — stage 3 will populate downstream from the registry
        "lineage": {
            "upstream":   [],
            "downstream": [],
        },
    }


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Lineage context injection
# ═════════════════════════════════════════════════════════════════════════════


def inject_lineage_context(
    contract: dict,
    lineage_path: str | None,
    registry_path: str | None,
    contract_id: str,
) -> dict:
    """
    Enrich the contract's lineage section from the lineage snapshot and registry.

    downstream_nodes_from_lineage
        Node IDs reachable from seed nodes (those whose node_id contains
        contract_id) via PRODUCES or WRITES edges.  BFS, unlimited depth.
        This is enrichment only — not the blast-radius source.

    registry_subscribers
        subscriber_id values from subscriptions.yaml where contract_id matches.
        These are the PRIMARY blast-radius source (CLAUDE.md architectural rule 1).

    The mandatory note is required by CLAUDE.md to document the principle.
    """
    downstream_nodes: list[str] = []
    registry_subscribers: list[str] = []

    # ── Registry subscribers ─────────────────────────────────────────────────
    if registry_path and Path(registry_path).exists():
        with open(registry_path, encoding="utf-8") as fh:
            registry = yaml.safe_load(fh) or {}
        for sub in registry.get("subscriptions", []):
            if sub.get("contract_id") == contract_id:
                registry_subscribers.append(sub["subscriber_id"])
        print(
            f"  Registry: {len(registry_subscribers)} subscriber(s) for {contract_id}"
        )
    elif registry_path:
        print(f"  WARNING: registry not found: {registry_path}", file=sys.stderr)

    # ── Downstream nodes from lineage graph ──────────────────────────────────
    if lineage_path and Path(lineage_path).exists():
        # Most recent snapshot = last non-empty line of the JSONL
        last_snapshot: dict | None = None
        with open(lineage_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    last_snapshot = json.loads(line)

        if last_snapshot:
            nodes = last_snapshot.get("nodes", [])
            edges = last_snapshot.get("edges", [])

            # Seed set: nodes whose node_id contains the contract_id string
            seed_ids: set[str] = {
                n["node_id"]
                for n in nodes
                if contract_id in n.get("node_id", "")
            }

            # BFS over PRODUCES and WRITES edges
            visited: set[str] = set(seed_ids)
            frontier: set[str] = set(seed_ids)
            while frontier:
                next_frontier: set[str] = set()
                for edge in edges:
                    if (
                        edge.get("source") in frontier
                        and edge.get("relationship") in {"PRODUCES", "WRITES"}
                    ):
                        target = edge["target"]
                        if target not in visited:
                            visited.add(target)
                            next_frontier.add(target)
                frontier = next_frontier

            # Exclude seeds; report only reachable downstream nodes
            downstream_nodes = sorted(visited - seed_ids)
            print(
                f"  Lineage graph: {len(seed_ids)} seed node(s), "
                f"{len(downstream_nodes)} downstream node(s) via PRODUCES/WRITES"
            )
    elif lineage_path:
        print(f"  WARNING: lineage file not found: {lineage_path}", file=sys.stderr)

    contract["lineage"] = {
        "upstream": contract.get("lineage", {}).get("upstream", []),
        "downstream_nodes_from_lineage": downstream_nodes,
        "registry_subscribers": registry_subscribers,
        "note": (
            "Blast radius uses registry_subscribers as primary source. "
            "downstream_nodes_from_lineage is enrichment only."
        ),
    }
    return contract


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 4 — Build dbt schema and write all outputs
# ═════════════════════════════════════════════════════════════════════════════


def build_dbt_schema(contract: dict) -> dict:
    """
    Produce a valid dbt schema.yml dict (version: 2) from a Bitol contract.

    Tests applied per column:
      required=True          → not_null test
      format=uuid            → not_null test (if not already added)
      enum values present    → accepted_values test
      'confidence' in name   → dbt_utils.accepted_range(min_value=0.0, max_value=1.0)

    The model name is contract_id with hyphens replaced by underscores.
    """
    contract_id = contract["id"]
    model_name = contract_id.replace("-", "_")
    schema_section = contract.get("schema", {})

    columns: list[dict] = []
    for col_name, clause in schema_section.items():
        tests: list = []

        if clause.get("required"):
            tests.append("not_null")

        if clause.get("format") == "uuid" and "not_null" not in tests:
            tests.append("not_null")

        if clause.get("enum"):
            tests.append({"accepted_values": {"values": clause["enum"]}})

        if "confidence" in col_name and clause.get("type") == "number":
            tests.append(
                {
                    "dbt_utils.accepted_range": {
                        "min_value": 0.0,
                        "max_value": 1.0,
                    }
                }
            )

        if tests:
            columns.append({"name": col_name, "tests": tests})

    return {
        "version": 2,
        "models": [
            {
                "name": model_name,
                "description": contract.get("info", {}).get("description", ""),
                "columns": columns,
            }
        ],
    }


def write_contract(
    contract: dict,
    output_dir: Path,
    contract_id: str,
    snapshot_only: bool = False,
) -> None:
    """
    Stage 4: Write contract outputs.

    snapshot_only=False (default):
      1. Primary contract YAML  → {output_dir}/{filename}.yaml
      2. Timestamped snapshot   → schema_snapshots/{contract_id}/{YYYYMMDD_HHMMSS}.yaml
      3. dbt schema.yml         → {output_dir}/{filename}_dbt.yml

    snapshot_only=True (use when running generator on a second data version for
    schema evolution diffing — e.g. violated/evolved data):
      2. Timestamped snapshot only — primary contract and dbt are NOT overwritten.
    """
    filename = contract_id
    yaml_opts: dict = dict(default_flow_style=False, sort_keys=False, allow_unicode=True)

    # 1. Primary contract — skipped in snapshot_only mode
    if not snapshot_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        primary_path = output_dir / f"{filename}.yaml"
        with primary_path.open("w", encoding="utf-8") as fh:
            yaml.dump(contract, fh, **yaml_opts)
        print(f"\nContract written  → {primary_path}")

    # 2. Timestamped snapshot (CLAUDE.md rule: every generator run writes one)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    snapshot_dir = Path("schema_snapshots") / contract_id
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{timestamp}.yaml"
    with snapshot_path.open("w", encoding="utf-8") as fh:
        yaml.dump(contract, fh, **yaml_opts)
    print(f"Snapshot written  → {snapshot_path}")

    # 3. dbt schema — skipped in snapshot_only mode
    if not snapshot_only:
        dbt_schema = build_dbt_schema(contract)
        dbt_path = output_dir / f"{filename}_dbt.yml"
        with dbt_path.open("w", encoding="utf-8") as fh:
            yaml.dump(dbt_schema, fh, **yaml_opts)
        print(f"dbt schema written → {dbt_path}")


# ═════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═════════════════════════════════════════════════════════════════════════════


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Bitol data contract from a JSONL source file."
    )
    parser.add_argument(
        "--source", required=True,
        help="Path to input JSONL file",
    )
    parser.add_argument(
        "--contract-id", required=True, dest="contract_id",
        help="Contract identifier string",
    )
    parser.add_argument(
        "--lineage", default=None,
        help="Path to lineage_snapshots.jsonl (stage 3: lineage enrichment)",
    )
    parser.add_argument(
        "--registry", default=None,
        help="Path to subscriptions.yaml (stage 3: registry subscribers)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory for generated contract YAML files",
    )
    parser.add_argument(
        "--snapshot-only", action="store_true", dest="snapshot_only",
        help=(
            "Write only a timestamped snapshot for schema evolution diffing. "
            "Does NOT overwrite the primary contract or dbt file. "
            "Use this when running the generator on evolved/violated data."
        ),
    )
    args = parser.parse_args(argv)

    # ── Stage 1: load → detect array key → flatten → profile ────────────────
    print(f"Loading {args.source} …")
    records = load_jsonl(args.source)
    if not records:
        print(f"ERROR: source file is empty: {args.source}", file=sys.stderr)
        return 1
    print(f"  {len(records)} records loaded")

    array_key = _detect_array_key(records)
    if array_key:
        print(
            f"  Detected array key: '{array_key}' — "
            f"flattening with prefix '{array_key}_'"
        )

    flat = flatten_records(records, array_key=array_key)
    if array_key:
        print(f"  Flattened: {len(records)} parent records → {len(flat)} rows")

    df = pd.DataFrame(flat)
    print(f"  {len(df.columns)} columns after flattening")

    profiles = [profile_column(df[col], col) for col in df.columns]

    # ── Write statistical baseline (first clean run only) ────────────────────
    print("\nWriting generator baseline …")
    _write_generator_baseline(profiles)

    # ── Stage 2: build contract ──────────────────────────────────────────────
    contract = build_contract(
        profiles,
        contract_id=args.contract_id,
        source_path=args.source,
        n_records=len(flat),
        array_key=array_key,
    )

    clause_count = len(contract["schema"])
    if clause_count < 8:
        print(
            f"WARNING: only {clause_count} schema clauses — "
            "CLAUDE.md requires minimum 8",
            file=sys.stderr,
        )
    else:
        print(f"  {clause_count} schema clauses generated (≥ 8 ✓)")

    # ── LLM annotation for ambiguous columns ─────────────────────────────────
    ambiguous = [p for p in profiles if _is_ambiguous_column(p)]
    if ambiguous:
        print(f"\nLLM annotation — {len(ambiguous)} ambiguous column(s) …")
        for prof in ambiguous:
            annotation = llm_annotate_column(prof)
            if annotation:
                contract["schema"][prof["name"]]["description"] = annotation
                print(f"  {prof['name']}: {annotation[:80]}")
    else:
        print("\nLLM annotation — no ambiguous columns detected.")

    # ── Stage 3: inject lineage context ──────────────────────────────────────
    print("\nStage 3 — Lineage context injection …")
    contract = inject_lineage_context(
        contract,
        lineage_path=args.lineage,
        registry_path=args.registry,
        contract_id=args.contract_id,
    )

    # ── Stage 4: write contract, snapshot, and dbt schema ────────────────────
    print("\nStage 4 — Writing outputs …")
    if args.snapshot_only:
        print("  --snapshot-only: writing snapshot only, primary contract unchanged.")
    write_contract(
        contract,
        output_dir=Path(args.output),
        contract_id=args.contract_id,
        snapshot_only=args.snapshot_only,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
