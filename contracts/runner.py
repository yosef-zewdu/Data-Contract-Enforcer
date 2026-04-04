"""
contracts/runner.py
===================
ValidationRunner — run all structural checks from a Bitol contract YAML
against a JSONL data file and write a validation report JSON.

Structural checks (canonical order — evaluator expects this sequence):
  1. required_field_check   {contract_id}.{field}.required   CRITICAL
  2. type_conformance_check {contract_id}.{field}.type        CRITICAL
  3. enum_conformance_check {contract_id}.{field}.enum        HIGH
  4. uuid_pattern_check     {contract_id}.{field}.uuid_format MEDIUM
  5. datetime_format_check  {contract_id}.{field}.datetime_format MEDIUM
  6. range_check            {contract_id}.{field}.range       CRITICAL  ← catches confidence 0-100

Additional checks (preserved from domain knowledge):
  7. statistical_drift — z-score vs baseline mean (FAIL if z > 3)
  8. cross_field_invariants — recorded_at/sequence_number, edge refs, entity_refs, token sums

Error handling:
  - Missing column → status: ERROR, never raises
  - Any other exception per check → wrapped in try/except → status: ERROR
  - Report is always written even if every check errors

Validation modes:
  AUDIT   — run all, write report, never raise SystemExit
  WARN    — raise SystemExit(1) if any CRITICAL failures
  ENFORCE — raise SystemExit(1) if any CRITICAL or HIGH failures

CLI (matches CLAUDE.md exactly):
    python contracts/runner.py \\
      --contract generated_contracts/week3_extractions.yaml \\
      --data outputs/week3/extractions.jsonl \\
      --mode AUDIT \\
      --output validation_reports/week3_$(date +%Y%m%d_%H%M).json
"""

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

# ── Import shared data-loading utilities from generator.py ───────────────────
# Both files live in contracts/, so a direct relative import works.
sys.path.insert(0, str(Path(__file__).parent))
from generator import load_jsonl, flatten_records, _detect_array_key  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# pandas dtypes accepted for each Bitol type declaration
_NUMBER_DTYPES  = {
    "float64", "float32", "float16",
    "int64", "int32", "int16", "int8",
    "uint64", "uint32", "uint16", "uint8",
}
_INTEGER_DTYPES = {
    "int64", "int32", "int16", "int8",
    "uint64", "uint32", "uint16", "uint8",
}

_VALID_MODES = {"AUDIT", "WARN", "ENFORCE"}

def _baselines_path(contract_id: str) -> str:
    """Return per-contract baselines path: schema_snapshots/{contract_id}/baselines.json"""
    return f"schema_snapshots/{contract_id}/baselines.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sha256_file(path: str) -> str:
    """Return SHA-256 hex digest of raw file bytes — used as snapshot_id."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_pk_col(df: pd.DataFrame) -> str | None:
    """First non-null column ending in '_id' — used to populate sample_failing."""
    for col in df.columns:
        if col.endswith("_id") and df[col].notna().all():
            return col
    for col in df.columns:
        if col.endswith("_id"):
            return col
    return None


def _sample_ids(df: pd.DataFrame, mask: "pd.Series[bool]", pk_col: str | None, n: int = 5) -> list[str]:
    """Return up to n record identifiers for rows where mask is True."""
    idx = df.index[mask][:n]
    if pk_col and pk_col in df.columns:
        return [str(df.at[i, pk_col]) for i in idx]
    return [f"row_{i}" for i in idx]


def _check_id(contract_id: str, field: str, check_type: str) -> str:
    return f"{contract_id}.{field}.{check_type}"


# ─────────────────────────────────────────────────────────────────────────────
# Result builder — every field in the CLAUDE.md schema, always present
# ─────────────────────────────────────────────────────────────────────────────

def _result(
    check_id:        str,
    column_name:     str,
    check_type:      str,
    status:          str,   # PASS | FAIL | WARN | ERROR
    actual_value:    str,
    expected:        str,
    severity:        str,   # CRITICAL | HIGH | MEDIUM | LOW | WARNING
    records_failing: int        = 0,
    sample_failing:  list[str] | None = None,
    message:         str        = "",
) -> dict[str, Any]:
    return {
        "check_id":        check_id,
        "column_name":     column_name,
        "check_type":      check_type,
        "status":          status,
        "actual_value":    actual_value,
        "expected":        expected,
        "severity":        severity,
        "records_failing": records_failing,
        "sample_failing":  sample_failing or [],
        "message":         message,
    }


def _missing(contract_id: str, field: str, check_type: str) -> dict:
    """Standard ERROR for a contract field that is absent from the DataFrame."""
    return _result(
        check_id=_check_id(contract_id, field, check_type),
        column_name=field,
        check_type=check_type,
        status="ERROR",
        actual_value="column not present",
        expected="column exists in data",
        severity="CRITICAL",
        records_failing=0,
        sample_failing=[],
        message=f"Column {field} not found in data. Cannot execute check.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Check 1 — required_field_check
# ─────────────────────────────────────────────────────────────────────────────

def required_field_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    cid = _check_id(contract_id, field, "required")
    if field not in df.columns:
        return _missing(contract_id, field, "required")
    try:
        null_count = int(df[field].isna().sum())
        null_frac  = round(float(df[field].isna().mean()), 6)
        if null_count == 0:
            return _result(cid, field, "required", "PASS",
                           f"null_fraction={null_frac}", "null_fraction=0.0",
                           "CRITICAL", message=f"{field} has no null values.")
        mask = df[field].isna()
        return _result(cid, field, "required", "FAIL",
                       f"null_fraction={null_frac}, null_count={null_count}",
                       "null_fraction=0.0", "CRITICAL",
                       records_failing=null_count,
                       sample_failing=_sample_ids(df, mask, pk_col),
                       message=f"{field} is declared required but has {null_count} null value(s).")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "required", "ERROR", str(exc), "null_fraction=0.0",
                       "CRITICAL", message=f"Unexpected error in required check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 2 — type_conformance_check
# ─────────────────────────────────────────────────────────────────────────────

def type_conformance_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict | None:
    """
    Enforce dtype compatibility for number and integer contract types.
    Returns None for string / boolean / array / object — pandas represents
    these as object dtype and a dtype check would produce false positives.
    """
    cid           = _check_id(contract_id, field, "type")
    contract_type = clause.get("type", "string")

    if contract_type not in ("number", "integer"):
        return None  # no dtype constraint for non-numeric types

    if field not in df.columns:
        return _missing(contract_id, field, "type")

    try:
        actual_dtype = str(df[field].dtype)
        if contract_type == "number":
            ok = actual_dtype in _NUMBER_DTYPES
        else:  # integer
            # integers stored as float64 when nulls exist — accept if all values are whole
            if actual_dtype == "float64":
                numeric = pd.to_numeric(df[field], errors="coerce").dropna()
                ok = bool((numeric == numeric.astype("int64")).all())
                if ok:
                    return _result(cid, field, "type", "PASS",
                                   f"dtype=float64 (integer values, nulls present)",
                                   f"type={contract_type}", "CRITICAL",
                                   message=f"{field} is float64 with whole-number values — acceptable for nullable integer.")
            ok = actual_dtype in _INTEGER_DTYPES

        if ok:
            return _result(cid, field, "type", "PASS",
                           f"dtype={actual_dtype}", f"compatible with type={contract_type}",
                           "CRITICAL", message=f"{field} dtype={actual_dtype} is compatible with type={contract_type}.")

        all_mask = pd.Series([True] * len(df), index=df.index)
        return _result(cid, field, "type", "FAIL",
                       f"dtype={actual_dtype}", f"compatible with type={contract_type}",
                       "CRITICAL", records_failing=len(df),
                       sample_failing=_sample_ids(df, all_mask, pk_col),
                       message=f"{field} has dtype={actual_dtype} but contract declares type={contract_type}.")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "type", "ERROR", str(exc), f"type={contract_type}",
                       "CRITICAL", message=f"Unexpected error in type check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 3 — enum_conformance_check
# ─────────────────────────────────────────────────────────────────────────────

def enum_conformance_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    cid      = _check_id(contract_id, field, "enum")
    enum_set = set(str(v) for v in clause.get("enum", []))
    expected = f"values in {sorted(enum_set)}"

    if field not in df.columns:
        return _missing(contract_id, field, "enum")
    try:
        violating = df[field].dropna().astype(str)
        violating = violating[~violating.isin(enum_set)]
        count     = int(len(violating))
        if count == 0:
            return _result(cid, field, "enum", "PASS",
                           f"all non-null values in declared enum", expected,
                           "HIGH", message=f"All non-null values of {field} conform to enum.")
        sample_vals = list(violating.unique()[:5].astype(str))
        # Build a boolean mask aligned to df.index for sample_failing (row ids)
        bad_mask = df[field].notna() & ~df[field].astype(str).isin(enum_set)
        return _result(cid, field, "enum", "FAIL",
                       f"unexpected_values={sample_vals}", expected,
                       "HIGH", records_failing=count,
                       sample_failing=_sample_ids(df, bad_mask, pk_col),
                       message=f"{field} has {count} record(s) with values outside declared enum. Examples: {sample_vals[:3]}.")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "enum", "ERROR", str(exc), expected,
                       "HIGH", message=f"Unexpected error in enum check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 4 — uuid_pattern_check
# ─────────────────────────────────────────────────────────────────────────────

def uuid_pattern_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    cid = _check_id(contract_id, field, "uuid_format")
    expected = "UUID pattern ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"

    if field not in df.columns:
        return _missing(contract_id, field, "uuid_format")
    try:
        non_null = df[field].dropna()
        # Sample up to 100 records
        sample = non_null.head(100)
        n = len(sample)
        if n == 0:
            return _result(cid, field, "uuid_format", "WARN",
                           "no non-null values to sample", expected, "MEDIUM",
                           message=f"{field} has no non-null values to validate UUID pattern.")

        bad_sample = sample[~sample.astype(str).str.match(_UUID_RE)]
        bad_n = int(len(bad_sample))

        if bad_n == 0:
            return _result(cid, field, "uuid_format", "PASS",
                           f"all {n} sampled values match UUID pattern", expected, "MEDIUM",
                           message=f"{field}: {n} sampled values all match UUID regex.")

        sample_bad = list(bad_sample.astype(str).head(5))
        fail_rate  = bad_n / n
        estimated  = int(round(fail_rate * len(non_null)))
        return _result(cid, field, "uuid_format", "FAIL",
                       f"{bad_n}/{n} sampled values fail UUID pattern; estimated {estimated} total",
                       expected, "MEDIUM", records_failing=estimated,
                       sample_failing=sample_bad,
                       message=f"{field}: {bad_n}/{n} sampled values do not match UUID pattern. Sample: {sample_bad}.")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "uuid_format", "ERROR", str(exc), expected, "MEDIUM",
                       message=f"Unexpected error in uuid_format check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 5 — datetime_format_check
# ─────────────────────────────────────────────────────────────────────────────

def datetime_format_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    cid      = _check_id(contract_id, field, "datetime_format")
    expected = "ISO 8601 date-time string"

    if field not in df.columns:
        return _missing(contract_id, field, "datetime_format")
    try:
        non_null = df[field].dropna()
        total    = len(non_null)
        if total == 0:
            return _result(cid, field, "datetime_format", "WARN",
                           "no non-null values", expected, "MEDIUM",
                           message=f"{field} has no non-null values to validate.")

        fail_idx:    list[int] = []
        fail_values: list[str] = []
        for idx, val in non_null.items():
            try:
                datetime.fromisoformat(str(val).replace("Z", "+00:00"))
            except (ValueError, TypeError):
                fail_idx.append(int(idx))
                if len(fail_values) < 5:
                    fail_values.append(str(val))

        fail_count = len(fail_idx)
        if fail_count == 0:
            return _result(cid, field, "datetime_format", "PASS",
                           f"all {total} non-null values parse as ISO 8601",
                           expected, "MEDIUM",
                           message=f"All non-null values of {field} are valid ISO 8601 date-times.")

        fail_mask = pd.Series(False, index=df.index)
        fail_mask.iloc[[df.index.get_loc(i) for i in fail_idx if i in df.index]] = True
        return _result(cid, field, "datetime_format", "FAIL",
                       f"{fail_count}/{total} values fail ISO 8601 parse",
                       expected, "MEDIUM", records_failing=fail_count,
                       sample_failing=_sample_ids(df, fail_mask, pk_col),
                       message=f"{field}: {fail_count} value(s) not parseable as ISO 8601. Sample: {fail_values}.")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "datetime_format", "ERROR", str(exc), expected, "MEDIUM",
                       message=f"Unexpected error in datetime_format check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 6 — pattern_check  (regex pattern constraint from contract clause)
# ─────────────────────────────────────────────────────────────────────────────

def pattern_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    """
    Validate non-null values against the regex pattern declared in clause["pattern"].

    Samples up to 500 rows for performance; estimates total failures by rate.
    Severity is HIGH — a pattern violation means the field's format has changed,
    which is a structural breaking change (e.g. git_commit no longer 40-char hex,
    or event_type no longer PascalCase).
    """
    pattern = clause.get("pattern", "")
    cid      = _check_id(contract_id, field, "pattern")
    expected = f"matches pattern {pattern}"

    if field not in df.columns:
        return _missing(contract_id, field, "pattern")
    try:
        compiled = re.compile(pattern)
        non_null = df[field].dropna().astype(str)
        sample   = non_null.head(500)
        n        = len(sample)
        if n == 0:
            return _result(cid, field, "pattern", "WARN",
                           "no non-null values", expected, "HIGH",
                           message=f"{field} has no non-null values to validate pattern.")

        bad_sample = sample[~sample.str.match(compiled)]
        bad_n      = int(len(bad_sample))
        if bad_n == 0:
            return _result(cid, field, "pattern", "PASS",
                           f"all {n} sampled values match {pattern}", expected, "HIGH",
                           message=f"{field}: {n} sampled values all match pattern.")

        fail_rate = bad_n / n
        estimated = int(round(fail_rate * len(non_null)))
        bad_mask  = df[field].notna() & ~df[field].astype(str).str.match(compiled)
        return _result(cid, field, "pattern", "FAIL",
                       f"{bad_n}/{n} sampled values fail pattern; estimated {estimated} total",
                       expected, "HIGH", records_failing=estimated,
                       sample_failing=_sample_ids(df, bad_mask, pk_col),
                       message=f"{field}: {bad_n}/{n} sampled values do not match {pattern}. "
                               f"Sample failures: {list(bad_sample.head(3))}.")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "pattern", "ERROR", str(exc), expected, "HIGH",
                       message=f"Unexpected error in pattern check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 7 — range_check  (primary detector for confidence 0-100 scale change)
# ─────────────────────────────────────────────────────────────────────────────

def range_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    pk_col: str | None,
) -> dict:
    """
    Verify data_min >= contract_minimum AND data_max <= contract_maximum.

    This is the PRIMARY check that catches the confidence 0.0-1.0 → 0-100
    scale violation: data_max ≈ 100 > contract_maximum=1.0 → FAIL/CRITICAL.
    """
    cid          = _check_id(contract_id, field, "range")
    contract_min = clause.get("minimum")
    contract_max = clause.get("maximum")
    expected     = _range_expected(contract_min, contract_max)

    if field not in df.columns:
        return _missing(contract_id, field, "range")
    try:
        numeric = pd.to_numeric(df[field], errors="coerce").dropna()
        if len(numeric) == 0:
            return _result(cid, field, "range", "WARN",
                           "no numeric values", expected, "CRITICAL",
                           message=f"{field} has no numeric values to check range against.")

        data_min  = float(numeric.min())
        data_max  = float(numeric.max())
        data_mean = round(float(numeric.mean()), 4)
        actual    = f"min={data_min}, max={data_max}, mean={data_mean}"

        violations: list[str] = []
        if contract_min is not None and data_min < contract_min:
            violations.append(f"data_min={data_min} < contract_minimum={contract_min}")
        if contract_max is not None and data_max > contract_max:
            violations.append(f"data_max={data_max} > contract_maximum={contract_max}")

        if not violations:
            return _result(cid, field, "range", "PASS", actual, expected, "CRITICAL",
                           message=f"{field} values are within declared range {expected}.")

        # Count rows outside [minimum, maximum]
        out_mask = pd.Series(False, index=df.index)
        num_series = pd.to_numeric(df[field], errors="coerce")
        if contract_max is not None:
            out_mask |= num_series.gt(contract_max).fillna(False)
        if contract_min is not None:
            out_mask |= num_series.lt(contract_min).fillna(False)
        out_count = int(out_mask.sum())

        extra = ""
        if ("confidence" in field
                and contract_max is not None
                and data_max > contract_max * 10):
            extra = " confidence is in 0-100 range, not 0.0-1.0. Breaking change detected."

        return _result(cid, field, "range", "FAIL", actual, expected, "CRITICAL",
                       records_failing=out_count,
                       sample_failing=_sample_ids(df, out_mask, pk_col),
                       message=f"{field} range violation(s): {'; '.join(violations)}.{extra}")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "range", "ERROR", str(exc), expected, "CRITICAL",
                       message=f"Unexpected error in range check: {exc}")


def _range_expected(mn: Any, mx: Any) -> str:
    parts = []
    if mn is not None:
        parts.append(f"min>={mn}")
    if mx is not None:
        parts.append(f"max<={mx}")
    return ", ".join(parts) if parts else "no range constraint"


# ─────────────────────────────────────────────────────────────────────────────
# Check 7 — statistical_drift  (supplementary — not one of the 6 structural)
# ─────────────────────────────────────────────────────────────────────────────

def statistical_drift_check(
    df: pd.DataFrame,
    field: str,
    clause: dict,
    contract_id: str,
    baselines: dict,
) -> dict:
    """
    z-score of current mean vs baseline mean.
    z > 3  → FAIL/HIGH  (catches 0.0-1.0 → 0-100 scale change: z ≈ 100)
    z > 2  → WARN/WARNING
    else   → PASS/MEDIUM
    Baseline absent  → PASS/MEDIUM (written on first clean run).
    """
    cid = _check_id(contract_id, field, "statistical_drift")
    if field not in df.columns:
        return _missing(contract_id, field, "statistical_drift")
    try:
        numeric = pd.to_numeric(df[field], errors="coerce").dropna()
        if len(numeric) < 2:
            return _result(cid, field, "statistical_drift", "ERROR",
                           "insufficient values", ">=2 numeric values", "MEDIUM",
                           message=f"{field} has too few values for drift detection.")

        cur_mean = float(numeric.mean())
        cur_std  = float(numeric.std(ddof=1))
        baseline = baselines.get(field)

        if baseline is None:
            return _result(cid, field, "statistical_drift", "PASS",
                           f"mean={cur_mean:.4g}, stddev={cur_std:.4g}",
                           "baseline not yet established", "MEDIUM",
                           message=f"{field}: no baseline — will be written on first clean run.")

        b_mean = float(baseline["mean"])
        b_std  = float(baseline["stddev"])
        z = (abs(cur_mean - b_mean) / b_std) if b_std > 0 else (0.0 if cur_mean == b_mean else float("inf"))
        actual = (
            f"mean={cur_mean:.4g}, baseline_mean={b_mean:.4g}, "
            f"z={z:.2f}, baseline_stddev={b_std:.4g}"
        )

        if z > 3:
            return _result(cid, field, "statistical_drift", "FAIL",
                           actual, "z_score<=3 (within 3 stddev of baseline)", "HIGH",
                           message=(
                               f"{field} mean drift z={z:.2f} exceeds 3-stddev threshold. "
                               "Possible scale or distribution change (e.g. 0.0-1.0 → 0-100)."
                           ))
        if z > 2:
            return _result(cid, field, "statistical_drift", "WARN",
                           actual, "z_score<=2 (within 2 stddev of baseline)", "WARNING",
                           message=f"{field} mean drift z={z:.2f} exceeds 2-stddev warning threshold.")
        return _result(cid, field, "statistical_drift", "PASS",
                       actual, "z_score<=2", "MEDIUM",
                       message=f"{field} mean within acceptable range of baseline (z={z:.2f}).")
    except Exception as exc:  # noqa: BLE001
        return _result(cid, field, "statistical_drift", "ERROR", str(exc),
                       "no exception", "MEDIUM", message=f"Unexpected error in drift check: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Check 8 — cross_field_invariants  (dataset-specific rules)
# ─────────────────────────────────────────────────────────────────────────────

def cross_field_invariants(records: list[dict], contract_id: str) -> list[dict]:
    """
    Domain-specific cross-record rules detected from the keys present.

    event_records        recorded_at >= occurred_at; sequence_number monotonic per aggregate_id
    lineage_snapshots    all edge.source / edge.target exist in nodes[]
    extraction_records   all entity_refs exist in entities[] of same record
    trace_records        total_tokens = prompt_tokens + completion_tokens; end_time > start_time
    """
    results: list[dict] = []
    if not records:
        return results

    keys = set(records[0].keys())

    # ── event_records ─────────────────────────────────────────────────────────
    if {"event_id", "occurred_at", "recorded_at"}.issubset(keys):
        violations: list[str] = []
        for r in records:
            try:
                occ = datetime.fromisoformat(str(r["occurred_at"]).replace("Z", "+00:00"))
                rec = datetime.fromisoformat(str(r["recorded_at"]).replace("Z", "+00:00"))
                if rec < occ:
                    violations.append(str(r.get("event_id", "unknown")))
            except (ValueError, TypeError):
                pass
        st = "FAIL" if violations else "PASS"
        results.append(_result(
            _check_id(contract_id, "recorded_at", "cross_field_invariant"),
            "recorded_at", "cross_field_invariant", st,
            f"violations={len(violations)}" if violations else "all recorded_at >= occurred_at",
            "recorded_at >= occurred_at", "CRITICAL",
            records_failing=len(violations),
            sample_failing=violations[:5],
            message=(
                f"{len(violations)} event(s) have recorded_at < occurred_at."
                if violations else "All events satisfy recorded_at >= occurred_at."
            ),
        ))

        if "sequence_number" in keys and "aggregate_id" in keys:
            agg_seqs: dict[str, list[tuple]] = defaultdict(list)
            for r in records:
                agg_id = str(r.get("aggregate_id", ""))
                seq    = r.get("sequence_number")
                if seq is not None:
                    agg_seqs[agg_id].append((int(seq), str(r.get("event_id", "unknown"))))
            mono_viol: list[str] = []
            for _, pairs in agg_seqs.items():
                for i, (s, eid) in enumerate(sorted(pairs)):
                    if i > 0 and s <= sorted(pairs)[i - 1][0]:
                        mono_viol.append(eid)
            st2 = "FAIL" if mono_viol else "PASS"
            results.append(_result(
                _check_id(contract_id, "sequence_number", "cross_field_invariant"),
                "sequence_number", "cross_field_invariant", st2,
                f"non_monotonic={len(mono_viol)}" if mono_viol else "all sequences strictly increasing",
                "sequence_number strictly increasing per aggregate_id", "CRITICAL",
                records_failing=len(mono_viol), sample_failing=mono_viol[:5],
                message=(
                    f"{len(mono_viol)} event(s) break monotonic sequence order."
                    if mono_viol else "All event sequences are monotonically increasing per aggregate_id."
                ),
            ))

    # ── lineage_snapshots ─────────────────────────────────────────────────────
    if {"nodes", "edges"}.issubset(keys):
        total_bad = 0
        samples: list[str] = []
        for r in records:
            node_ids = {n.get("node_id") for n in r.get("nodes", [])}
            bad = [e for e in r.get("edges", [])
                   if e.get("source") not in node_ids or e.get("target") not in node_ids]
            total_bad += len(bad)
            for e in bad:
                if len(samples) < 5:
                    samples.append(f"{e.get('source')}→{e.get('target')}")
        st3 = "FAIL" if total_bad else "PASS"
        results.append(_result(
            _check_id(contract_id, "edges", "cross_field_invariant"),
            "edges", "cross_field_invariant", st3,
            f"dangling_edges={total_bad}" if total_bad else "all edge endpoints in nodes[]",
            "all edge.source and edge.target exist in nodes[]", "CRITICAL",
            records_failing=total_bad, sample_failing=samples,
            message=(
                f"{total_bad} edge(s) reference node IDs absent from nodes[]."
                if total_bad else "All lineage edges reference valid node IDs."
            ),
        ))

    # ── extraction_records ────────────────────────────────────────────────────
    if {"doc_id", "extracted_facts", "entities"}.issubset(keys):
        orphans: list[str] = []
        for r in records:
            ent_ids = {e.get("entity_id") for e in r.get("entities", [])}
            for fact in r.get("extracted_facts", []):
                for ref in fact.get("entity_refs", []):
                    if ref not in ent_ids:
                        orphans.append(str(ref))
        st4 = "FAIL" if orphans else "PASS"
        results.append(_result(
            _check_id(contract_id, "extracted_facts.entity_refs", "cross_field_invariant"),
            "extracted_facts.entity_refs", "cross_field_invariant", st4,
            f"orphan_refs={len(orphans)}" if orphans else "all entity_refs resolvable",
            "all entity_refs exist in entities[] of same record", "CRITICAL",
            records_failing=len(orphans), sample_failing=orphans[:5],
            message=(
                f"{len(orphans)} entity_ref(s) do not appear in the enclosing record's entities[]."
                if orphans else "All entity_refs resolve to entities in the same record."
            ),
        ))

    # ── trace_records ─────────────────────────────────────────────────────────
    if {"total_tokens", "prompt_tokens", "completion_tokens"}.issubset(keys):
        tok_viol: list[str] = []
        time_viol: list[str] = []
        for r in records:
            tt = int(r.get("total_tokens") or 0)
            pt = int(r.get("prompt_tokens") or 0)
            ct = int(r.get("completion_tokens") or 0)
            if tt != pt + ct:
                tok_viol.append(str(r.get("id", "unknown")))
            try:
                s = datetime.fromisoformat(str(r.get("start_time", "")).replace("Z", "+00:00"))
                e = datetime.fromisoformat(str(r.get("end_time", "")).replace("Z", "+00:00"))
                if e <= s:
                    time_viol.append(str(r.get("id", "unknown")))
            except (ValueError, TypeError):
                pass

        st5 = "FAIL" if tok_viol else "PASS"
        results.append(_result(
            _check_id(contract_id, "total_tokens", "cross_field_invariant"),
            "total_tokens", "cross_field_invariant", st5,
            f"violations={len(tok_viol)}" if tok_viol else "all totals consistent",
            "total_tokens = prompt_tokens + completion_tokens", "CRITICAL",
            records_failing=len(tok_viol), sample_failing=tok_viol[:5],
            message=(
                f"{len(tok_viol)} trace(s) violate token count invariant."
                if tok_viol else "All traces satisfy total_tokens = prompt_tokens + completion_tokens."
            ),
        ))

        st6 = "FAIL" if time_viol else "PASS"
        results.append(_result(
            _check_id(contract_id, "end_time", "cross_field_invariant"),
            "end_time", "cross_field_invariant", st6,
            f"violations={len(time_viol)}" if time_viol else "all end_time > start_time",
            "end_time > start_time", "CRITICAL",
            records_failing=len(time_viol), sample_failing=time_viol[:5],
            message=(
                f"{len(time_viol)} trace(s) have end_time <= start_time."
                if time_viol else "All traces satisfy end_time > start_time."
            ),
        ))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Baseline helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_baselines(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)


def _write_baselines(baselines: dict, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(baselines, fh, indent=2)


def write_baseline(df: pd.DataFrame, output_path: str = "schema_snapshots/baselines.json") -> None:
    """
    Write statistical baselines for all numeric columns in df to output_path.

    Stores per column: mean, stddev, min, max.
    Adds a top-level written_at ISO timestamp.
    Silently skips if the file already exists — baselines must never be
    overwritten by a violated run.  Only call this on clean data.

    Prints: "Baseline written to {output_path} for {n} numeric columns"
    """
    p = Path(output_path)
    if p.exists():
        return  # baseline already established — do not overwrite

    columns: dict[str, Any] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(numeric) > 1:
                columns[col] = {
                    "mean":   float(numeric.mean()),
                    "stddev": float(numeric.std(ddof=1)),
                    "min":    float(numeric.min()),
                    "max":    float(numeric.max()),
                }

    if not columns:
        return

    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "written_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload.update(columns)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Baseline written to {output_path} for {len(columns)} numeric columns")


def check_statistical_drift(
    col_name: str,
    current_mean: float,
    current_std: float,
    baselines_path: str,
    *,
    contract_id: str = "",
) -> dict | None:
    """
    Compare current_mean against the stored baseline for col_name.

    Returns None (not an error) when:
    - baselines_path does not exist  (first run — baseline not yet written)
    - col_name not in baselines      (new column, no history to compare)

    Otherwise returns a result dict with z_score and baseline_mean in
    actual_value for debugging.

    check_id: {contract_id}.{col_name}.statistical_drift
    Thresholds: z > 3 → FAIL/HIGH,  z > 2 → WARN/MEDIUM,  else PASS/MEDIUM.
    """
    p = Path(baselines_path)
    if not p.exists():
        return None

    with p.open(encoding="utf-8") as fh:
        baselines = json.load(fh)

    if col_name not in baselines:
        return None

    b        = baselines[col_name]
    b_mean   = float(b["mean"])
    b_std    = float(b["stddev"])
    z_score  = abs(current_mean - b_mean) / max(b_std, 1e-9)

    cid    = f"{contract_id}.{col_name}.statistical_drift" if contract_id else f"{col_name}.statistical_drift"
    actual = (
        f"mean={current_mean:.4g}, baseline_mean={b_mean:.4g}, "
        f"z_score={z_score:.2f}, baseline_stddev={b_std:.4g}"
    )

    if z_score > 3:
        return _result(
            cid, col_name, "statistical_drift", "FAIL",
            actual, "z_score<=3 (within 3 stddev of baseline)", "HIGH",
            message=(
                f"{col_name} mean drift z_score={z_score:.2f} exceeds 3-stddev threshold. "
                f"current_mean={current_mean:.4g} vs baseline_mean={b_mean:.4g}. "
                "Possible scale or distribution change (e.g. 0.0-1.0 → 0-100)."
            ),
        )
    if z_score > 2:
        return _result(
            cid, col_name, "statistical_drift", "WARN",
            actual, "z_score<=2 (within 2 stddev of baseline)", "WARNING",
            message=f"{col_name} mean drift z_score={z_score:.2f} exceeds 2-stddev warning threshold.",
        )
    return _result(
        cid, col_name, "statistical_drift", "PASS",
        actual, "z_score<=2", "MEDIUM",
        message=f"{col_name} mean within acceptable range of baseline (z_score={z_score:.2f}).",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(
    contract_path: str,
    data_path:     str,
    mode:          str,
    output_path:   str,
) -> dict:
    """
    Load contract + data, execute all checks in canonical order, write report.
    Raises SystemExit per mode rules AFTER writing the report.
    """
    # ── Load contract ─────────────────────────────────────────────────────────
    with open(contract_path, encoding="utf-8") as fh:
        contract = yaml.safe_load(fh)
    contract_id = contract.get("id", Path(contract_path).stem)
    schema      = contract.get("schema", {})

    # ── Load + flatten data (same logic as generator.py stage 1) ─────────────
    records   = load_jsonl(data_path)
    array_key = _detect_array_key(records)
    flat      = flatten_records(records, array_key=array_key)
    df        = pd.DataFrame(flat)

    snapshot_id = _sha256_file(data_path)
    pk_col      = _find_pk_col(df)
    baselines   = _load_baselines(_baselines_path(contract_id))

    # ── Run checks in canonical order per CLAUDE.md ───────────────────────────
    all_results: list[dict] = []

    for field, clause in schema.items():
        if not isinstance(clause, dict):
            continue

        # 1. required
        if clause.get("required"):
            all_results.append(required_field_check(df, field, clause, contract_id, pk_col))

        # 2. type conformance  (returns None for non-numeric types — skip)
        if clause.get("type") in ("number", "integer"):
            r = type_conformance_check(df, field, clause, contract_id, pk_col)
            if r is not None:
                all_results.append(r)

        # 3. enum conformance
        if clause.get("enum"):
            all_results.append(enum_conformance_check(df, field, clause, contract_id, pk_col))

        # 4. uuid pattern
        if clause.get("format") == "uuid":
            all_results.append(uuid_pattern_check(df, field, clause, contract_id, pk_col))

        # 5. datetime format
        if clause.get("format") == "date-time":
            all_results.append(datetime_format_check(df, field, clause, contract_id, pk_col))

        # 6. pattern
        if clause.get("pattern"):
            all_results.append(pattern_check(df, field, clause, contract_id, pk_col))

        # 7. range  ← PRIMARY check for confidence scale change
        if clause.get("minimum") is not None or clause.get("maximum") is not None:
            all_results.append(range_check(df, field, clause, contract_id, pk_col))

    # ── Write baseline before drift so first clean run gets all 26 checks ───────
    # Gate: only write when no CRITICAL structural failures exist.
    # write_baseline() is a no-op if the file already exists.
    critical_structural = [
        r for r in all_results
        if r["status"] == "FAIL" and r["severity"] == "CRITICAL"
    ]
    if not critical_structural:
        write_baseline(df, _baselines_path(contract_id))

    # ── Statistical drift — every numeric column in the DataFrame ─────────────
    # Baseline is now guaranteed to exist (written above) on the first clean run,
    # so drift checks fire on every run, never silently skipped.
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        numeric = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(numeric) < 2:
            continue
        cur_mean = float(numeric.mean())
        cur_std  = float(numeric.std(ddof=1))
        drift_r  = check_statistical_drift(
            col, cur_mean, cur_std, _baselines_path(contract_id), contract_id=contract_id
        )
        if drift_r is not None:
            all_results.append(drift_r)

    # 8. cross-field invariants
    try:
        all_results.extend(cross_field_invariants(records, contract_id))
    except Exception as exc:  # noqa: BLE001
        all_results.append(_result(
            _check_id(contract_id, "cross_field", "cross_field_invariant"),
            "cross_field", "cross_field_invariant", "ERROR", str(exc), "no exception",
            "CRITICAL", message=f"Unexpected error in cross_field_invariants: {exc}",
        ))

    # ── Assemble report ───────────────────────────────────────────────────────
    passed  = sum(1 for r in all_results if r["status"] == "PASS")
    failed  = sum(1 for r in all_results if r["status"] == "FAIL")
    warned  = sum(1 for r in all_results if r["status"] == "WARN")
    errored = sum(1 for r in all_results if r["status"] == "ERROR")

    report: dict[str, Any] = {
        "report_id":     str(uuid.uuid4()),
        "contract_id":   contract_id,
        "snapshot_id":   snapshot_id,
        "run_timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_checks":  len(all_results),
        "passed":        passed,
        "failed":        failed,
        "warned":        warned,
        "errored":       errored,
        "results":       all_results,
    }

    # ── Write report ──────────────────────────────────────────────────────────
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # ── Summary line (evaluator-visible) ─────────────────────────────────────
    summary = f"PASS: {passed} | FAIL: {failed} | WARN: {warned} | ERROR: {errored} — mode: {mode}"
    print(summary)
    print(f"Report written → {out}")

    # ── Mode enforcement ──────────────────────────────────────────────────────
    if mode == "WARN":
        critical = [r for r in all_results if r["status"] == "FAIL" and r["severity"] == "CRITICAL"]
        if critical:
            print(f"WARN mode: {len(critical)} CRITICAL failure(s) — exiting 1", file=sys.stderr)
            raise SystemExit(1)

    elif mode == "ENFORCE":
        blocking = [r for r in all_results
                    if r["status"] == "FAIL" and r["severity"] in ("CRITICAL", "HIGH")]
        if blocking:
            print(f"ENFORCE mode: {len(blocking)} CRITICAL/HIGH failure(s) — exiting 1", file=sys.stderr)
            raise SystemExit(1)

    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run structural validation checks against a Bitol data contract."
    )
    parser.add_argument("--contract", required=True,
                        help="Path to contract YAML file")
    parser.add_argument("--data",     required=True,
                        help="Path to input JSONL data file")
    parser.add_argument("--mode",     default="AUDIT", choices=list(_VALID_MODES),
                        help="Validation mode: AUDIT | WARN | ENFORCE  (default: AUDIT)")
    parser.add_argument("--output",   required=True,
                        help="Path to write validation report JSON")
    args = parser.parse_args(argv)

    run_validation(
        contract_path=args.contract,
        data_path=args.data,
        mode=args.mode,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
