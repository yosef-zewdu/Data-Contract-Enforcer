"""
contracts/report_generator.py
==============================
EnforcerReport — aggregates all validation outputs into a single enforcer report.

Reads:
  - validation_reports/*.json      — validation run outputs from runner.py
  - violation_log/violations.jsonl — attributed violations from attributor.py
  - contract_registry/subscriptions.yaml
  - validation_reports/ai_extensions.json (optional)

Writes:
  - enforcer_report/report_data.json

Output schema is fixed — defined in CLAUDE.md. Do not deviate.

CLI (matches CLAUDE.md exactly):
    python contracts/report_generator.py \\
      --reports-dir validation_reports/ \\
      --violations violation_log/violations.jsonl \\
      --registry contract_registry/subscriptions.yaml \\
      --output enforcer_report/report_data.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Severity ordering — higher index = higher severity
# ─────────────────────────────────────────────────────────────────────────────

_SEVERITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "WARNING": 0}
_SEVERITY_DEDUCTIONS = {"CRITICAL": 20}


# ─────────────────────────────────────────────────────────────────────────────
# load_all_reports
# ─────────────────────────────────────────────────────────────────────────────

def load_all_reports(reports_dir: str) -> list[dict]:
    """
    Glob all *.json files in reports_dir.
    Skip files that don't match the validation report schema (missing 'results' key).
    Returns list of parsed report dicts.
    """
    pattern = str(Path(reports_dir) / "*.json")
    paths = sorted(glob.glob(pattern))

    reports: list[dict] = []
    for path in paths:
        # Skip the ai_extensions report — handled separately in main()
        if Path(path).name == "ai_extensions.json":
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        # Must have 'results' key to be a valid validation report
        if "results" not in data:
            continue
        reports.append(data)

    print(f"Loaded {len(reports)} validation reports from {reports_dir}")
    return reports


def load_schema_evolution_reports(reports_dir: str) -> list[dict]:
    """
    Glob schema_evolution_*.json files in reports_dir.
    Returns list of parsed SchemaEvolutionAnalyzer output dicts.
    """
    pattern = str(Path(reports_dir) / "schema_evolution_*.json")
    paths = sorted(glob.glob(pattern))

    evolution_reports: list[dict] = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        if "compatibility_verdict" in data:
            evolution_reports.append(data)

    return evolution_reports


def build_schema_changes_section(evolution_reports: list[dict]) -> dict:
    """
    Produce the 'schema_changes_detected' section from SchemaEvolutionAnalyzer outputs.

    Structure:
      total_contracts_analyzed: int
      contracts_with_breaking_changes: int
      contracts_with_compatible_changes: int
      changes: list — one entry per contract with any changes
    """
    if not evolution_reports:
        return {
            "total_contracts_analyzed": 0,
            "contracts_with_breaking_changes": 0,
            "contracts_with_compatible_changes": 0,
            "changes": [],
        }

    breaking_count = 0
    compatible_count = 0
    changes = []

    for report in evolution_reports:
        verdict = report.get("compatibility_verdict", "NO_CHANGE")
        if verdict == "NO_CHANGE":
            continue

        if verdict == "BREAKING":
            breaking_count += 1
        elif verdict == "COMPATIBLE":
            compatible_count += 1

        diffs = report.get("diffs", [])
        changes.append({
            "contract_id": report.get("contract_id"),
            "compatibility_verdict": verdict,
            "previous_snapshot": report.get("previous_snapshot"),
            "current_snapshot": report.get("current_snapshot"),
            "breaking_changes": report.get("breaking_changes", 0),
            "compatible_changes": report.get("compatible_changes", 0),
            "changed_fields": [
                {
                    "field": d["field"],
                    "change_type": d["change_type"],
                    "severity": d.get("severity"),
                    "description": d.get("description"),
                }
                for d in diffs
            ],
            "affected_subscribers": [
                s["subscriber_id"]
                for s in report.get("affected_subscribers", [])
            ],
            "rollback_plan": report.get("rollback_plan"),
        })

    return {
        "total_contracts_analyzed": len(evolution_reports),
        "contracts_with_breaking_changes": breaking_count,
        "contracts_with_compatible_changes": compatible_count,
        "changes": changes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# compute_health_score
# ─────────────────────────────────────────────────────────────────────────────

def compute_health_score(reports: list[dict]) -> tuple[int, list[dict]]:
    """
    Health score formula:
      base = (checks_passed / total_checks) × 100
      then subtract 20 per CRITICAL violation
      clamp to 0–100.

    Returns (score, all_failing_results).
    Each failing result is augmented with '_contract_id' from its parent report.
    """
    failing: list[dict] = []
    total_checks = 0
    passed_checks = 0
    severity_deductions = 0

    for report in reports:
        contract_id = report.get("contract_id", "unknown")
        all_results = report.get("results", [])
        report_max_records = max(
            (r.get("records_failing", 0) for r in all_results), default=0
        )
        for result in all_results:
            total_checks += 1
            status = result.get("status")
            if status == "PASS":
                passed_checks += 1
            else:
                augmented = dict(result)
                augmented["_contract_id"] = contract_id
                augmented["_report_max_records"] = report_max_records
                failing.append(augmented)
                severity = result.get("severity", "LOW").upper()
                severity_deductions += _SEVERITY_DEDUCTIONS.get(severity, 0)

    if total_checks == 0:
        return 100, failing

    base = (passed_checks / total_checks) * 100
    score = int(max(0, min(100, base - severity_deductions)))
    return score, failing


# ─────────────────────────────────────────────────────────────────────────────
# plain_language_violation
# ─────────────────────────────────────────────────────────────────────────────

def plain_language_violation(result: dict, registry_path: str) -> str:
    """
    Produce a plain-English sentence describing one failing result:

    "The '{column_name}' field in {contract_id} failed its {check_type} check
    (expected {expected}, found {actual_value}). {records_failing} records affected.
    Downstream subscribers: {subscriber list}."
    """
    column_name = result.get("column_name", "unknown")
    # contract_id was attached by compute_health_score; fall back to check_id prefix
    contract_id = result.get("_contract_id") or _contract_id_from_check(
        result.get("check_id", "")
    )
    check_type = result.get("check_type", "unknown")
    expected = result.get("expected", "N/A")
    actual = result.get("actual_value", "N/A")
    records_failing = result.get("records_failing", 0)
    # Drift is a batch-level check — records_failing is always 0 because no individual
    # row is flagged; the entire batch is affected. Use the batch size instead.
    if records_failing == 0 and check_type == "statistical_drift":
        records_failing = result.get("_report_max_records", 0)

    # Look up downstream subscribers from registry
    try:
        with open(registry_path, encoding="utf-8") as fh:
            registry = yaml.safe_load(fh) or {}
        subs = [
            s["subscriber_id"]
            for s in registry.get("subscriptions", [])
            if s.get("contract_id") == contract_id
        ]
        subscriber_str = ", ".join(subs) if subs else "No registered subscribers found."
    except (OSError, yaml.YAMLError):
        subscriber_str = "No registered subscribers found."

    return (
        f"The '{column_name}' field in {contract_id} failed its {check_type} check "
        f"(expected {expected}, found {actual}). "
        f"{records_failing} records affected. "
        f"Downstream subscribers: {subscriber_str}."
    )


def _contract_id_from_check(check_id: str) -> str:
    """
    Extract contract_id from a check_id like
    'week3-document-refinery-extractions.doc_id.required'.
    The contract_id is all segments before the first dot.
    """
    return check_id.split(".")[0] if "." in check_id else check_id


# ─────────────────────────────────────────────────────────────────────────────
# generate_recommendations
# ─────────────────────────────────────────────────────────────────────────────

def _load_violations(violations_path: str) -> list[dict]:
    """Load violations JSONL; return empty list if file missing or unreadable."""
    violations: list[dict] = []
    try:
        with open(violations_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    violations.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        pass
    return violations


def _server_path_for_contract(contract_id: str) -> str:
    """
    Attempt to read the server path from the generated contract YAML.
    Falls back to a derived outputs/ path if the YAML is not found.
    """
    # Try to find the YAML in generated_contracts/
    slug = contract_id.replace("-", "_")
    candidates = [
        Path("generated_contracts") / f"{contract_id}.yaml",
        Path("generated_contracts") / f"{slug}.yaml",
    ]
    for path in candidates:
        if path.exists():
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = yaml.safe_load(fh) or {}
                servers = doc.get("servers", {})
                if isinstance(servers, dict):
                    for _name, srv in servers.items():
                        if isinstance(srv, dict) and "path" in srv:
                            return srv["path"]
            except (OSError, yaml.YAMLError):
                pass

    # Fallback: derive from contract_id segments
    # e.g. week3-document-refinery-extractions → outputs/week3/extractions.jsonl
    parts = contract_id.split("-")
    if parts:
        week = parts[0]  # "week3"
        # Use the last meaningful segment as filename hint
        tail = parts[-1] if len(parts) > 1 else "records"
        return f"outputs/{week}/{tail}.jsonl"
    return f"outputs/{contract_id}.jsonl"


def generate_recommendations(
    failing_results: list[dict],
    violations_path: str,
    registry_path: str,
) -> list[str]:
    """
    Produce exactly 3 actionable recommendations.

    Each references:
    - A specific file path (from blame_chain in violations.jsonl or contract server path)
    - The specific field to fix
    - The contract clause (check_id) that defines the requirement

    Format:
      "Update {file_path} to output {field} as {expected} per contract {contract_id}
       clause {check_id}."
    """
    violations = _load_violations(violations_path)
    # Build a lookup: check_id → file_path from the first blame chain entry that has
    # a real commit hash and author (skip synthetic "unknown" fallback entries).
    blame_file_by_check: dict[str, str] = {}
    for v in violations:
        cid = v.get("check_id", "")
        chain = v.get("blame_chain", [])
        if not (chain and cid):
            continue
        for entry in chain:
            if entry.get("commit_hash", "unknown") == "unknown":
                continue
            if entry.get("author", "unknown") == "unknown":
                continue
            fp = entry.get("file_path", "")
            if fp and fp not in (".", "unknown"):
                blame_file_by_check[cid] = fp
                break
        # No real commit found — leave cid absent so the caller falls back to
        # the contract's servers.local.path via _server_path_for_contract().

    # Sort failing results by severity descending
    sorted_fails = sorted(
        failing_results,
        key=lambda r: _SEVERITY_ORDER.get(r.get("severity", "LOW").upper(), 0),
        reverse=True,
    )

    recommendations: list[str] = []
    seen_check_ids: set[str] = set()

    for result in sorted_fails:
        if len(recommendations) >= 3:
            break
        check_id = result.get("check_id", "")
        if check_id in seen_check_ids:
            continue
        seen_check_ids.add(check_id)

        contract_id = result.get("_contract_id") or _contract_id_from_check(check_id)
        field = result.get("column_name", "unknown")
        expected = result.get("expected", "the contracted type/range")

        # Prefer blame_chain file path; fall back to server path
        file_path = blame_file_by_check.get(check_id) or _server_path_for_contract(
            contract_id
        )

        rec = (
            f"Update {file_path} to output {field} as {expected} "
            f"per contract {contract_id} clause {check_id}."
        )
        recommendations.append(rec)

    # If fewer than 3 specific violations exist, pad with proactive recommendations
    # that reference real file paths and contract ids — never generic advice.
    if len(recommendations) < 3:
        # Load registry to pull real contract ids for proactive recs
        try:
            with open(registry_path, encoding="utf-8") as fh:
                registry = yaml.safe_load(fh) or {}
            contract_ids = [
                s["contract_id"]
                for s in registry.get("subscriptions", [])
                if "contract_id" in s
            ]
        except (OSError, yaml.YAMLError):
            contract_ids = []

        # Proactive recommendation pool — always references a real path or contract id.
        # Ordered from most to least impactful; we draw from the top until we have 3.
        proactive_pool: list[str] = [
            (
                "Add contracts/runner.py as a required CI step before any Week 3 "
                "deployment to prevent confidence scale violations in "
                f"{_server_path_for_contract('week3-document-refinery-extractions')} "
                "from reaching production."
            ),
            (
                "Schedule a monthly baseline refresh in schema_snapshots/baselines.json "
                "to recalibrate drift thresholds after intentional schema changes in "
                f"contract {contract_ids[0]}."
                if contract_ids else
                "Schedule a monthly baseline refresh in schema_snapshots/baselines.json "
                "to recalibrate drift thresholds after intentional schema changes."
            ),
            (
                "Add a pre-commit hook that runs contracts/runner.py --mode WARN against "
                f"{_server_path_for_contract('week5-event-records')} "
                "to catch sequence_number monotonicity regressions before they are committed."
            ),
            (
                "Register a ENFORCE-mode subscription in contract_registry/subscriptions.yaml "
                f"for contract {contract_ids[-1]} to block downstream consumers "
                "from receiving data that fails critical checks."
                if contract_ids else
                "Register ENFORCE-mode subscriptions in contract_registry/subscriptions.yaml "
                "to block downstream consumers from receiving data that fails critical checks."
            ),
        ]

        for rec in proactive_pool:
            if len(recommendations) >= 3:
                break
            if rec not in recommendations:
                recommendations.append(rec)

    return recommendations[:3]


# ─────────────────────────────────────────────────────────────────────────────
# Period helper
# ─────────────────────────────────────────────────────────────────────────────

def _compute_period(reports: list[dict]) -> str:
    """Return 'YYYY-MM-DD to YYYY-MM-DD' spanning all report run_timestamps."""
    timestamps: list[str] = []
    for r in reports:
        ts = r.get("run_timestamp", "")
        if ts:
            timestamps.append(ts)
    if not timestamps:
        today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        return f"{today} to {today}"
    # Parse and sort
    dts: list[datetime] = []
    for ts in timestamps:
        try:
            dts.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
        except ValueError:
            pass
    if not dts:
        today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        return f"{today} to {today}"
    earliest = min(dts).strftime("%Y-%m-%d")
    latest = max(dts).strftime("%Y-%m-%d")
    return f"{earliest} to {latest}"


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate enforcer report from validation outputs."
    )
    parser.add_argument(
        "--reports-dir",
        default="validation_reports/",
        help="Directory containing validation report JSON files",
    )
    parser.add_argument(
        "--violations",
        default="violation_log/violations.jsonl",
        help="Path to violation log JSONL",
    )
    parser.add_argument(
        "--registry",
        default="contract_registry/subscriptions.yaml",
        help="Path to subscriptions.yaml",
    )
    parser.add_argument(
        "--output",
        default="enforcer_report/report_data.json",
        help="Path to write report_data.json",
    )
    args = parser.parse_args(argv)

    # ── Load validation reports ───────────────────────────────────────────────
    reports = load_all_reports(args.reports_dir)

    # ── Compute health score + gather all failing results ─────────────────────
    score, failing_results = compute_health_score(reports)

    # ── Severity breakdown (across all failing results) ───────────────────────
    violations_by_severity: dict[str, int] = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
    }
    for r in failing_results:
        sev = r.get("severity", "LOW").upper()
        if sev in violations_by_severity:
            violations_by_severity[sev] += 1
        else:
            violations_by_severity["LOW"] += 1

    # ── Health narrative ──────────────────────────────────────────────────────
    critical_count = violations_by_severity["CRITICAL"]
    if critical_count > 0:
        health_narrative = (
            f"Score {score}/100. "
            f"{critical_count} critical issue{'s' if critical_count > 1 else ''} "
            f"require{'s' if critical_count == 1 else ''} immediate action."
        )
    elif score < 80:
        high_count = violations_by_severity["HIGH"]
        health_narrative = (
            f"Score {score}/100. "
            f"{high_count} high-severity issue{'s' if high_count != 1 else ''} "
            f"detected — review before next production run."
        )
    elif score < 100:
        total_issues = sum(violations_by_severity.values())
        health_narrative = (
            f"Score {score}/100. "
            f"{total_issues} non-critical issue{'s' if total_issues != 1 else ''} "
            f"detected — monitor for escalation."
        )
    else:
        health_narrative = "Score 100/100. All checks passed. No violations detected."

    # ── Top 3 violations (CRITICAL first, then HIGH, MEDIUM, LOW) ────────────
    sorted_fails = sorted(
        failing_results,
        key=lambda r: _SEVERITY_ORDER.get(r.get("severity", "LOW").upper(), 0),
        reverse=True,
    )
    top_3 = sorted_fails[:3]
    top_violations = [
        plain_language_violation(r, args.registry) for r in top_3
    ]

    # ── AI risk — load ai_extensions.json if present ──────────────────────────
    ai_extensions_path = Path(args.reports_dir) / "ai_extensions.json"
    ai_risk: dict[str, Any] = {
        "embedding_drift": None,
        "output_violation_rate": None,
        "status": "UNKNOWN",
    }
    if ai_extensions_path.exists():
        try:
            with open(ai_extensions_path, encoding="utf-8") as fh:
                ai_data = json.load(fh)
            drift_info = ai_data.get("embedding_drift", {})
            rate_info = ai_data.get("output_violation_rate", {})
            drift_score = drift_info.get("drift_score")
            violation_rate = rate_info.get("violation_rate")
            drift_status = drift_info.get("status", "UNKNOWN")
            rate_status = rate_info.get("status", "UNKNOWN")
            # Overall AI risk status: PASS only if both pass
            if drift_status == "PASS" and rate_status in ("PASS", "BASELINE_SET"):
                overall_status = "PASS"
            elif drift_status in ("BASELINE_SET",) and rate_status in ("PASS", "BASELINE_SET"):
                overall_status = "BASELINE_SET"
            else:
                overall_status = "FAIL"
            ai_risk = {
                "embedding_drift": round(abs(float(drift_score or 0.0)), 6) if drift_score is not None else None,
                "output_violation_rate": round(float(violation_rate), 6) if violation_rate is not None else None,
                "status": overall_status,
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    # ── Schema changes ────────────────────────────────────────────────────────
    evolution_reports = load_schema_evolution_reports(args.reports_dir)
    schema_changes = build_schema_changes_section(evolution_reports)
    print(
        f"Schema evolution: {schema_changes['total_contracts_analyzed']} contract(s) analyzed, "
        f"{schema_changes['contracts_with_breaking_changes']} breaking."
    )

    # ── Recommendations ───────────────────────────────────────────────────────
    recommendations = generate_recommendations(
        failing_results, args.violations, args.registry
    )

    # ── Assemble report ───────────────────────────────────────────────────────
    report_data: dict[str, Any] = {
        "generated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period": _compute_period(reports),
        "data_health_score": score,
        "health_narrative": health_narrative,
        "top_violations": top_violations,
        "violations_by_severity": violations_by_severity,
        "schema_changes_detected": schema_changes,
        "ai_risk": ai_risk,
        "recommendations": recommendations,
    }

    # ── Write output ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2)
        fh.write("\n")

    print(
        f"Enforcer Report generated. Health score: {score}/100. "
        f"Report written to {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
