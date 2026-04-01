"""ValidationRunner — execute all contract checks against a data snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from contracts.generator import flatten_for_profile, load_jsonl

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_contract(path: str) -> dict:
    """Parse a Bitol contract YAML. Raises FileNotFoundError if missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Contract file not found: {path}")
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_baselines(path: str) -> dict:
    """Load baselines JSON. Returns empty dict if file missing."""
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_baselines(baselines: dict, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(baselines, fh, indent=2)


def _snapshot_id(data_path: str) -> str:
    """sha256 of input JSONL bytes — stable identifier for this data snapshot."""
    h = hashlib.sha256()
    with open(data_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Result builder
# ---------------------------------------------------------------------------

# check_id convention: {contract_id}.{column_name}.{check_type}
# Mirrors the challenge doc example: "week3.extracted_facts.confidence.range"


def _check_id(contract_id: str, column_name: str, check_type: str) -> str:
    return f"{contract_id}.{column_name}.{check_type}"


def _result(
    contract_id: str,
    column_name: str,
    check_type: str,
    status: str,   # PASS | FAIL | WARN | ERROR
    severity: str, # CRITICAL | HIGH | MEDIUM | LOW | WARNING
    actual_value: str,
    expected: str,
    records_failing: int = 0,
    sample_failing: list[str] | None = None,
    message: str = "",
) -> dict[str, Any]:
    return {
        "check_id": _check_id(contract_id, column_name, check_type),
        "column_name": column_name,
        "check_type": check_type,
        "status": status,
        "actual_value": actual_value,
        "expected": expected,
        "severity": severity,
        "records_failing": records_failing,
        "sample_failing": sample_failing or [],
        "message": message,
    }


def _missing_column(contract_id: str, col: str, check_type: str, expected: str) -> dict:
    """Standard ERROR result when a required column is absent from the data."""
    return _result(
        contract_id, col, check_type,
        "ERROR", "CRITICAL",
        "column not found in dataset", expected,
        message=f"Column '{col}' defined in contract but absent from data — cannot execute {check_type} check.",
    )


# ---------------------------------------------------------------------------
# Structural checks
# ---------------------------------------------------------------------------

def check_required(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict:
    """FAIL/CRITICAL if any null values in a required column."""
    if col not in df.columns:
        return _missing_column(contract_id, col, "required", "null_count=0")

    null_count = int(df[col].isna().sum())
    if null_count > 0:
        sample = [str(i) for i in df[df[col].isna()].index[:5].tolist()]
        return _result(
            contract_id, col, "required",
            "FAIL", "CRITICAL",
            f"null_count={null_count}", "null_count=0",
            records_failing=null_count,
            sample_failing=sample,
            message=f"Column '{col}' is declared required but contains {null_count} null value(s).",
        )
    return _result(
        contract_id, col, "required",
        "PASS", "CRITICAL",
        "null_count=0", "null_count=0",
        message=f"Column '{col}' has no nulls.",
    )


_CONTRACT_TYPE_TO_PANDAS: dict[str, list[str]] = {
    "string":  ["object"],
    "number":  ["float64", "float32", "float16"],
    "integer": ["int64", "int32", "int16", "int8", "uint64", "uint32", "uint16", "uint8"],
    "boolean": ["bool"],
    # array and object: kept as dtype=object in pandas — no strict dtype check possible
}


def check_type(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict | None:
    """
    FAIL/CRITICAL on dtype mismatch.
    Returns None for array/object columns where pandas dtype is always object.
    """
    contract_type = clause.get("type", "string")
    if contract_type in ("array", "object"):
        return None  # structural inspection not possible via dtype alone

    if col not in df.columns:
        return _missing_column(contract_id, col, "type", f"type={contract_type}")

    actual_dtype = str(df[col].dtype)
    allowed = _CONTRACT_TYPE_TO_PANDAS.get(contract_type, ["object"])

    # integers are often stored as float64 when nulls exist — accept float64 for integer type
    if contract_type == "integer" and actual_dtype == "float64":
        numeric = pd.to_numeric(df[col], errors="coerce").dropna()
        if (numeric == numeric.astype("int64")).all():
            return _result(
                contract_id, col, "type",
                "PASS", "CRITICAL",
                f"dtype=float64 (integer values, nulls present)", f"type={contract_type}",
                message=f"Column '{col}' is float64 with integer values — acceptable for nullable integer.",
            )

    if actual_dtype not in allowed:
        return _result(
            contract_id, col, "type",
            "FAIL", "CRITICAL",
            f"dtype={actual_dtype}", f"type={contract_type} (expected dtypes: {allowed})",
            records_failing=len(df),
            message=f"Column '{col}' dtype is '{actual_dtype}', contract expects '{contract_type}'.",
        )
    return _result(
        contract_id, col, "type",
        "PASS", "CRITICAL",
        f"dtype={actual_dtype}", f"type={contract_type}",
        message=f"Column '{col}' dtype matches contract.",
    )


_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)


def check_uuid_format(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict:
    """Verify UUID format. Samples 100 rows when >10k records."""
    if col not in df.columns:
        return _missing_column(contract_id, col, "uuid_format", "format=uuid ^[0-9a-f-]{36}$")

    non_null = df[col].dropna()
    sample = (
        non_null.sample(100, random_state=42) if len(non_null) > 10_000 else non_null
    )
    invalid = sample[~sample.astype(str).str.match(_UUID_RE)]

    if len(invalid) > 0:
        sample_vals = invalid.astype(str).head(5).tolist()
        return _result(
            contract_id, col, "uuid_format",
            "FAIL", "CRITICAL",
            f"invalid_count={len(invalid)} (of {len(sample)} sampled)",
            "format=uuid, pattern=^[0-9a-f-]{36}$",
            records_failing=len(invalid),
            sample_failing=sample_vals,
            message=f"Column '{col}' has {len(invalid)} value(s) not matching UUID format.",
        )
    sampled_note = f" (sampled {len(sample)} of {len(non_null)})" if len(non_null) > 10_000 else ""
    return _result(
        contract_id, col, "uuid_format",
        "PASS", "LOW",
        f"all values match UUID pattern{sampled_note}", "format=uuid",
        message=f"Column '{col}' UUID format valid.",
    )


def check_datetime_format(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict:
    """Verify ISO 8601 parseable. Reports count of failures."""
    if col not in df.columns:
        return _missing_column(contract_id, col, "datetime_format", "format=date-time (ISO 8601)")

    fail_count = 0
    sample_failing: list[str] = []

    for val in df[col].dropna():
        try:
            datetime.fromisoformat(str(val).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            fail_count += 1
            if len(sample_failing) < 5:
                sample_failing.append(str(val))

    if fail_count > 0:
        return _result(
            contract_id, col, "datetime_format",
            "FAIL", "CRITICAL",
            f"unparseable_count={fail_count}", "format=date-time (ISO 8601)",
            records_failing=fail_count,
            sample_failing=sample_failing,
            message=f"Column '{col}' has {fail_count} value(s) not parseable as ISO 8601.",
        )
    return _result(
        contract_id, col, "datetime_format",
        "PASS", "LOW",
        "all values ISO 8601 parseable", "format=date-time",
        message=f"Column '{col}' all timestamps are ISO 8601 compliant.",
    )


# ---------------------------------------------------------------------------
# Range check
# ---------------------------------------------------------------------------

def check_range(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict:
    """FAIL/CRITICAL if any values outside [minimum, maximum]."""
    minimum = clause.get("minimum")
    maximum = clause.get("maximum")
    expected = f"{'min>=' + str(minimum) if minimum is not None else ''}{', ' if minimum is not None and maximum is not None else ''}{'max<=' + str(maximum) if maximum is not None else ''}"

    if col not in df.columns:
        return _missing_column(contract_id, col, "range", expected)

    numeric = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(numeric) == 0:
        return _result(
            contract_id, col, "range",
            "ERROR", "CRITICAL",
            "no numeric values found", expected,
            message=f"Column '{col}' has no numeric values — cannot check range.",
        )

    mask = pd.Series(True, index=numeric.index)
    if minimum is not None:
        mask &= numeric >= minimum
    if maximum is not None:
        mask &= numeric <= maximum

    failing = numeric[~mask]
    actual = (
        f"min={float(numeric.min()):.4g}, max={float(numeric.max()):.4g}, "
        f"mean={float(numeric.mean()):.4g}"
    )

    if len(failing) > 0:
        sample_vals = [str(round(v, 4)) for v in failing.head(5).tolist()]
        return _result(
            contract_id, col, "range",
            "FAIL", "CRITICAL",
            actual, expected,
            records_failing=len(failing),
            sample_failing=sample_vals,
            message=(
                f"Column '{col}' has {len(failing)} value(s) outside [{minimum}, {maximum}]. "
                f"{actual}. Possible scale change."
            ),
        )
    return _result(
        contract_id, col, "range",
        "PASS", "CRITICAL",
        actual, expected,
        message=f"Column '{col}' all values within [{minimum}, {maximum}].",
    )


# ---------------------------------------------------------------------------
# Enum check
# ---------------------------------------------------------------------------

def check_enum(df: pd.DataFrame, col: str, clause: dict, contract_id: str) -> dict:
    """FAIL/HIGH if any values not in the allowed enum list."""
    allowed = set(str(v) for v in clause.get("enum", []))
    expected = f"enum={sorted(allowed)}"

    if col not in df.columns:
        return _missing_column(contract_id, col, "enum", expected)

    invalid = df[col].dropna().astype(str)
    invalid = invalid[~invalid.isin(allowed)]

    if len(invalid) > 0:
        invalid_unique = sorted(invalid.unique().tolist())[:5]
        return _result(
            contract_id, col, "enum",
            "FAIL", "HIGH",
            f"unexpected_values={invalid_unique}", expected,
            records_failing=len(invalid),
            sample_failing=[str(v) for v in invalid_unique],
            message=(
                f"Column '{col}' has {len(invalid)} value(s) not in enum. "
                f"Examples: {invalid_unique[:3]}."
            ),
        )
    return _result(
        contract_id, col, "enum",
        "PASS", "HIGH",
        f"all {len(df[col].dropna())} non-null values in enum", expected,
        message=f"Column '{col}' all values conform to enum.",
    )


# ---------------------------------------------------------------------------
# Statistical drift
# ---------------------------------------------------------------------------

def check_statistical_drift(
    df: pd.DataFrame,
    col: str,
    clause: dict,
    contract_id: str,
    baselines: dict,
) -> dict:
    """
    z-score vs baseline mean:
      z > 3  → FAIL/HIGH   (challenge doc: "FAIL if deviates by more than 3 stddev")
      z > 2  → WARN/MEDIUM (challenge doc: "WARNING if ... more than 2 stddev")
      else   → PASS/MEDIUM
    """
    if col not in df.columns:
        return _missing_column(contract_id, col, "statistical_drift", "within baseline stddev")

    numeric = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(numeric) < 2:
        return _result(
            contract_id, col, "statistical_drift",
            "ERROR", "MEDIUM",
            "insufficient non-null values", ">=2 numeric values for drift detection",
            message=f"Column '{col}' has too few values for drift detection.",
        )

    current_mean = float(numeric.mean())
    current_std = float(numeric.std(ddof=1))
    baseline = baselines.get(col)

    if baseline is None:
        return _result(
            contract_id, col, "statistical_drift",
            "PASS", "MEDIUM",
            f"mean={current_mean:.4g}, stddev={current_std:.4g}",
            "baseline not yet established",
            message=f"Column '{col}' has no baseline — will be written on first clean run.",
        )

    b_mean = baseline["mean"]
    b_std = baseline["stddev"]
    z = abs(current_mean - b_mean) / b_std if b_std > 0 else (0.0 if current_mean == b_mean else float("inf"))
    actual = (
        f"mean={current_mean:.4g}, baseline_mean={b_mean:.4g}, "
        f"z={z:.2f}, baseline_stddev={b_std:.4g}"
    )

    if z > 3:
        return _result(
            contract_id, col, "statistical_drift",
            "FAIL", "HIGH",
            actual, "z_score<=3 (within 3 stddev of baseline)",
            message=(
                f"Column '{col}' mean drift z={z:.2f} exceeds 3-stddev threshold. "
                "Possible scale or distribution change (e.g. 0.0–1.0 → 0–100)."
            ),
        )
    if z > 2:
        # Challenge doc calls this "WARNING" (near-threshold severity)
        return _result(
            contract_id, col, "statistical_drift",
            "WARN", "WARNING",
            actual, "z_score<=2 (within 2 stddev of baseline)",
            message=f"Column '{col}' mean drift z={z:.2f} exceeds 2-stddev warning threshold.",
        )
    return _result(
        contract_id, col, "statistical_drift",
        "PASS", "MEDIUM",
        actual, "z_score<=2",
        message=f"Column '{col}' mean within acceptable range of baseline (z={z:.2f}).",
    )


# ---------------------------------------------------------------------------
# Cross-field invariants (Requirements 7.x)
# ---------------------------------------------------------------------------

def check_cross_field_invariants(records: list[dict], contract_id: str) -> list[dict]:
    """
    Dataset-specific cross-field rules detected from available fields.

    event_records:    recorded_at >= occurred_at; sequence_number monotonic per aggregate_id
    lineage_snapshot: all edge.source and edge.target exist in nodes[]
    extraction_record: all entity_refs exist in entities[] of same record
    trace_records:    total_tokens = prompt_tokens + completion_tokens; end_time > start_time
    """
    results: list[dict] = []
    if not records:
        return results

    keys = set(records[0].keys())

    # ── event_records ────────────────────────────────────────────────────────
    if {"event_id", "occurred_at", "recorded_at"}.issubset(keys):
        # recorded_at >= occurred_at
        violations = []
        for r in records:
            try:
                occ = datetime.fromisoformat(str(r["occurred_at"]).replace("Z", "+00:00"))
                rec = datetime.fromisoformat(str(r["recorded_at"]).replace("Z", "+00:00"))
                if rec < occ:
                    violations.append(r.get("event_id", "unknown"))
            except (ValueError, TypeError):
                pass
        if violations:
            results.append(_result(
                contract_id, "recorded_at", "cross_field_invariant",
                "FAIL", "CRITICAL",
                f"violations={len(violations)}", "recorded_at >= occurred_at",
                records_failing=len(violations),
                sample_failing=[str(v) for v in violations[:5]],
                message=f"{len(violations)} event(s) have recorded_at < occurred_at.",
            ))
        else:
            results.append(_result(
                contract_id, "recorded_at", "cross_field_invariant",
                "PASS", "CRITICAL",
                "all recorded_at >= occurred_at", "recorded_at >= occurred_at",
                message="All events satisfy recorded_at >= occurred_at.",
            ))

        # sequence_number monotonically increasing per aggregate_id
        if "sequence_number" in keys and "aggregate_id" in keys:
            agg_seqs: dict[str, list[tuple]] = defaultdict(list)
            for r in records:
                agg_id = r.get("aggregate_id", "")
                seq = r.get("sequence_number")
                if seq is not None:
                    agg_seqs[agg_id].append((int(seq), r.get("event_id", "unknown")))

            mono_violations: list[str] = []
            for agg_id, seq_pairs in agg_seqs.items():
                sorted_pairs = sorted(seq_pairs, key=lambda x: x[0])
                for i in range(1, len(sorted_pairs)):
                    if sorted_pairs[i][0] <= sorted_pairs[i - 1][0]:
                        mono_violations.append(sorted_pairs[i][1])

            if mono_violations:
                results.append(_result(
                    contract_id, "sequence_number", "cross_field_invariant",
                    "FAIL", "CRITICAL",
                    f"non_monotonic_events={len(mono_violations)}",
                    "sequence_number strictly increasing per aggregate_id",
                    records_failing=len(mono_violations),
                    sample_failing=[str(v) for v in mono_violations[:5]],
                    message=(
                        f"{len(mono_violations)} event(s) break monotonic sequence order "
                        "within their aggregate stream."
                    ),
                ))
            else:
                results.append(_result(
                    contract_id, "sequence_number", "cross_field_invariant",
                    "PASS", "CRITICAL",
                    "all sequences strictly increasing per aggregate",
                    "sequence_number strictly increasing per aggregate_id",
                    message="All event sequences are monotonically increasing per aggregate_id.",
                ))

    # ── lineage_snapshots ────────────────────────────────────────────────────
    if {"nodes", "edges"}.issubset(keys):
        total_bad = 0
        samples: list[str] = []
        for r in records:
            node_ids = {n.get("node_id") for n in r.get("nodes", [])}
            bad = [e for e in r.get("edges", [])
                   if e.get("source") not in node_ids or e.get("target") not in node_ids]
            total_bad += len(bad)
            for e in bad[:5]:
                if len(samples) < 5:
                    samples.append(f"{e.get('source')}→{e.get('target')}")
        if total_bad > 0:
            results.append(_result(
                contract_id, "edges", "cross_field_invariant",
                "FAIL", "CRITICAL",
                f"dangling_edges={total_bad}",
                "all edge.source and edge.target exist in nodes[]",
                records_failing=total_bad,
                sample_failing=samples,
                message=f"{total_bad} edge(s) reference node IDs absent from nodes[].",
            ))
        else:
            results.append(_result(
                contract_id, "edges", "cross_field_invariant",
                "PASS", "CRITICAL",
                "all edge endpoints present in nodes[]",
                "all edge.source and edge.target exist in nodes[]",
                message="All lineage edges reference valid node IDs.",
            ))

    # ── extraction_records ───────────────────────────────────────────────────
    if {"doc_id", "extracted_facts", "entities"}.issubset(keys):
        orphan_refs: list[str] = []
        for r in records:
            entity_ids = {e.get("entity_id") for e in r.get("entities", [])}
            for fact in r.get("extracted_facts", []):
                for ref in fact.get("entity_refs", []):
                    if ref not in entity_ids:
                        orphan_refs.append(ref)
        if orphan_refs:
            results.append(_result(
                contract_id, "extracted_facts.entity_refs", "cross_field_invariant",
                "FAIL", "CRITICAL",
                f"orphan_refs={len(orphan_refs)}",
                "all entity_refs exist in entities[] of same record",
                records_failing=len(orphan_refs),
                sample_failing=[str(r) for r in orphan_refs[:5]],
                message=(
                    f"{len(orphan_refs)} entity_ref(s) in extracted_facts do not appear "
                    "in the enclosing record's entities[] array."
                ),
            ))
        else:
            results.append(_result(
                contract_id, "extracted_facts.entity_refs", "cross_field_invariant",
                "PASS", "CRITICAL",
                "all entity_refs resolvable within record",
                "all entity_refs exist in entities[] of same record",
                message="All entity_refs resolve to entities in the same record.",
            ))

    # ── trace_records ────────────────────────────────────────────────────────
    if {"total_tokens", "prompt_tokens", "completion_tokens"}.issubset(keys):
        token_violations: list[str] = []
        time_violations: list[str] = []
        for r in records:
            tt = r.get("total_tokens", 0) or 0
            pt = r.get("prompt_tokens", 0) or 0
            ct = r.get("completion_tokens", 0) or 0
            if tt != pt + ct:
                token_violations.append(r.get("id", "unknown"))
            try:
                s = datetime.fromisoformat(str(r.get("start_time", "")).replace("Z", "+00:00"))
                e = datetime.fromisoformat(str(r.get("end_time", "")).replace("Z", "+00:00"))
                if e <= s:
                    time_violations.append(r.get("id", "unknown"))
            except (ValueError, TypeError):
                pass

        status_tok = "FAIL" if token_violations else "PASS"
        results.append(_result(
            contract_id, "total_tokens", "cross_field_invariant",
            status_tok, "CRITICAL",
            f"violations={len(token_violations)}" if token_violations else "all totals consistent",
            "total_tokens = prompt_tokens + completion_tokens",
            records_failing=len(token_violations),
            sample_failing=[str(v) for v in token_violations[:5]],
            message=(
                f"{len(token_violations)} trace(s) violate token count invariant."
                if token_violations
                else "All trace records satisfy total_tokens = prompt_tokens + completion_tokens."
            ),
        ))
        status_time = "FAIL" if time_violations else "PASS"
        results.append(_result(
            contract_id, "end_time", "cross_field_invariant",
            status_time, "CRITICAL",
            f"violations={len(time_violations)}" if time_violations else "all end_time > start_time",
            "end_time > start_time",
            records_failing=len(time_violations),
            sample_failing=[str(v) for v in time_violations[:5]],
            message=(
                f"{len(time_violations)} trace(s) have end_time <= start_time."
                if time_violations
                else "All trace records satisfy end_time > start_time."
            ),
        ))

    return results


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_validation(
    contract: dict,
    records: list[dict],
    df: pd.DataFrame,
    baselines: dict,
) -> list[dict]:
    """
    Execute checks in order: structural → range → enum → drift → cross-field.
    Never raises. Returns status:ERROR for any unexecutable check.
    """
    contract_id = contract.get("id", "unknown")
    schema = contract.get("schema", {})
    results: list[dict] = []

    for col, clause in schema.items():
        col_type = clause.get("type", "string")

        # structural
        for fn, condition in [
            (check_required,      clause.get("required")),
            (check_type,          col_type not in ("array", "object")),
            (check_uuid_format,   clause.get("format") == "uuid"),
            (check_datetime_format, clause.get("format") == "date-time"),
        ]:
            if not condition:
                continue
            try:
                r = fn(df, col, clause, contract_id)
                if r is not None:
                    results.append(r)
            except Exception as exc:
                results.append(_result(
                    contract_id, col, fn.__name__.replace("check_", ""),
                    "ERROR", "CRITICAL", str(exc), "no exception", message=str(exc),
                ))

        # range
        if "minimum" in clause or "maximum" in clause:
            try:
                results.append(check_range(df, col, clause, contract_id))
            except Exception as exc:
                results.append(_result(
                    contract_id, col, "range", "ERROR", "CRITICAL",
                    str(exc), "no exception", message=str(exc),
                ))

        # enum
        if "enum" in clause:
            try:
                results.append(check_enum(df, col, clause, contract_id))
            except Exception as exc:
                results.append(_result(
                    contract_id, col, "enum", "ERROR", "HIGH",
                    str(exc), "no exception", message=str(exc),
                ))

        # statistical drift (numeric columns only)
        series = df.get(col, pd.Series(dtype=float))
        if col_type in ("number", "integer") or pd.api.types.is_numeric_dtype(series):
            try:
                results.append(check_statistical_drift(df, col, clause, contract_id, baselines))
            except Exception as exc:
                results.append(_result(
                    contract_id, col, "statistical_drift", "ERROR", "MEDIUM",
                    str(exc), "no exception", message=str(exc),
                ))

    # cross-field invariants
    try:
        results.extend(check_cross_field_invariants(records, contract_id))
    except Exception as exc:
        results.append(_result(
            contract_id, "cross_field", "cross_field_invariant",
            "ERROR", "CRITICAL", str(exc), "no exception", message=str(exc),
        ))

    return results


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _assemble_report(
    contract_id: str,
    snapshot_id: str,
    results: list[dict],
) -> dict:
    passed  = sum(1 for r in results if r["status"] == "PASS")
    failed  = sum(1 for r in results if r["status"] == "FAIL")
    warned  = sum(1 for r in results if r["status"] == "WARN")
    errored = sum(1 for r in results if r["status"] == "ERROR")
    return {
        "report_id":     str(uuid.uuid4()),
        "contract_id":   contract_id,
        "snapshot_id":   snapshot_id,
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "total_checks":  len(results),
        "passed":        passed,
        "failed":        failed,
        "warned":        warned,
        "errored":       errored,
        "results":       results,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """
    Usage:
        python contracts/runner.py \\
            --contract generated_contracts/week3-extractions.yaml \\
            --data     outputs/week3/extractions.jsonl \\
            --output   validation_reports/week3_$(date +%Y%m%d_%H%M).json
    """
    parser = argparse.ArgumentParser(
        description="Execute all contract checks against a data snapshot."
    )
    parser.add_argument("--contract", required=True, help="Path to Bitol contract YAML.")
    parser.add_argument("--data",     required=True, help="Path to data JSONL file.")
    parser.add_argument(
        "--output", default=None,
        help="Directory to write the validation report JSON. Omit to print to stdout.",
    )
    args = parser.parse_args(argv)

    # --- load contract ---
    try:
        contract = load_contract(args.contract)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # --- load data ---
    try:
        records = load_jsonl(args.data)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not records:
        print(f"ERROR: Data file is empty: {args.data}", file=sys.stderr)
        return 1

    snap_id = _snapshot_id(args.data)
    df = flatten_for_profile(records)
    contract_id = contract.get("id", "unknown")

    # baselines live alongside schema snapshots, one file per contract
    baselines_path = f"schema_snapshots/{contract_id}/baselines.json"
    baselines = load_baselines(baselines_path)

    results = run_validation(contract, records, df, baselines)

    # write baselines on first clean run (no FAIL or ERROR)
    if not baselines:
        if not any(r["status"] in ("FAIL", "ERROR") for r in results):
            new_baselines: dict = {}
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric = pd.to_numeric(df[col], errors="coerce").dropna()
                    if len(numeric) > 1:
                        new_baselines[col] = {
                            "mean":   float(numeric.mean()),
                            "stddev": float(numeric.std(ddof=1)),
                        }
            if new_baselines:
                write_baselines(new_baselines, baselines_path)
                print(f"Baselines written: {baselines_path}", file=sys.stderr)

    report = _assemble_report(contract_id, snap_id, results)

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{contract_id}_{timestamp}.json"
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Validation report written to: {out_path}")
    else:
        print(json.dumps(report, indent=2))

    return 1 if any(r["status"] in ("FAIL", "ERROR") for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
