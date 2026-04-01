"""Shared type aliases and TypedDicts for the Data Contract Enforcer."""

from __future__ import annotations

from typing import Any, TypedDict

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ContractDict = dict[str, Any]
RecordList = list[dict[str, Any]]

# ---------------------------------------------------------------------------
# CheckResult
# ---------------------------------------------------------------------------


class CheckResult(TypedDict):
    """Result of a single contract clause check."""

    check_id: str
    column_name: str
    check_type: str
    status: str          # PASS | FAIL | WARN | ERROR
    actual_value: str
    expected: str
    severity: str        # CRITICAL | HIGH | MEDIUM | LOW | WARNING
    records_failing: int
    sample_failing: list[str]
    message: str


# ---------------------------------------------------------------------------
# ValidationReport
# ---------------------------------------------------------------------------


class ValidationReport(TypedDict):
    """Full validation report produced by ValidationRunner."""

    report_id: str          # uuid-v4
    contract_id: str
    snapshot_id: str        # sha256 of input JSONL bytes
    run_timestamp: str      # ISO 8601
    total_checks: int
    passed: int
    failed: int
    warned: int
    errored: int
    results: list[CheckResult]
