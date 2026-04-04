"""
SchemaEvolutionAnalyzer — diffs the two most recent schema snapshots for a contract_id
and classifies breaking vs compatible changes per the CLAUDE.md table.

CLI:
    python contracts/schema_analyzer.py \
        --contract-id week3-document-refinery-extractions \
        --since "7 days ago" \
        --output validation_reports/schema_evolution_week3.json
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Snapshot loading
# ---------------------------------------------------------------------------

def load_snapshots(contract_id: str):
    """
    Return (previous_doc, previous_filename, current_doc, current_filename).
    Exits with code 0 (not an error) if fewer than 2 snapshots exist.
    """
    snap_dir = Path("schema_snapshots") / contract_id
    if not snap_dir.exists():
        print(f"Only one snapshot found for {contract_id}. "
              "Run generator on a second dataset to create a diff.")
        sys.exit(0)

    # Only YAML files with timestamp-style names (not baselines.json, etc.)
    candidates = sorted(
        [f for f in snap_dir.iterdir() if f.suffix in (".yaml", ".yml")],
        key=lambda f: f.name,
        reverse=True,
    )

    if len(candidates) < 2:
        print(f"Only one snapshot found for {contract_id}. "
              "Run generator on a second dataset to create a diff.")
        sys.exit(0)

    current_file = candidates[0]
    previous_file = candidates[1]

    with current_file.open() as fh:
        current_doc = yaml.safe_load(fh)
    with previous_file.open() as fh:
        previous_doc = yaml.safe_load(fh)

    return previous_doc, previous_file.name, current_doc, current_file.name


# ---------------------------------------------------------------------------
# Change classification
# ---------------------------------------------------------------------------

def _extract_alternation_set(pattern: str | None) -> set[str] | None:
    """
    Extract the set of pipe-separated alternatives from a simple anchored pattern
    like ``^(claude|gpt|qwen)-``.  Returns None when the pattern isn't in that form
    so the caller can fall back to string comparison.
    """
    import re as _re
    if pattern is None:
        return None
    m = _re.match(r"^\^?\((.+?)\)", pattern)
    if not m:
        return None
    return set(m.group(1).split("|"))


def _classify_pattern_change(
    field: str, old_pattern: str | None, new_pattern: str | None
) -> tuple[bool, str]:
    """
    Return (compatible, description) for a regex pattern change.

    Widening (new alternatives are a superset of old) → COMPATIBLE.
    Narrowing (old alternatives not all present in new) → BREAKING.
    Unrecognised form (non-alternation pattern) → BREAKING (conservative).
    """
    old_alts = _extract_alternation_set(old_pattern)
    new_alts = _extract_alternation_set(new_pattern)

    if old_alts is not None and new_alts is not None:
        removed = old_alts - new_alts
        if not removed:
            # New set is a superset — widening, backward compatible
            added = new_alts - old_alts
            suffix = f"; added: {sorted(added)}" if added else " (no net change)"
            return True, (
                f"Pattern of '{field}' widened — new alternatives are a superset of old"
                f"{suffix}. Backward compatible."
            )
        else:
            return False, (
                f"Pattern of '{field}' narrowed — removed alternatives {sorted(removed)}. "
                "Existing data matching removed alternatives will fail validation."
            )

    # Can't parse alternation form — compare strings
    if old_pattern == new_pattern:
        return True, f"Pattern of '{field}' unchanged."
    # Conservative: treat unknown pattern change as breaking
    return False, (
        f"Pattern of '{field}' changed from '{old_pattern}' to '{new_pattern}'. "
        "Unable to determine if change is widening or narrowing — classified as BREAKING."
    )


def classify_change(field: str, old_clause: dict | None, new_clause: dict | None) -> dict:
    """
    Classify a single field change per CLAUDE.md table.
    Returns a change dict ready for the diffs list.
    """
    if old_clause is None:
        # New field added
        required = bool(new_clause.get("required", False))
        if required:
            return {
                "field": field,
                "change_type": "field_added",
                "old_value": None,
                "new_value": new_clause,
                "compatible": False,
                "severity": "BREAKING",
                "description": f"New required field '{field}' added — consumers must handle it.",
            }
        else:
            return {
                "field": field,
                "change_type": "field_added",
                "old_value": None,
                "new_value": new_clause,
                "compatible": True,
                "severity": "COMPATIBLE",
                "description": f"Optional field '{field}' added — backward compatible.",
            }

    if new_clause is None:
        # Field removed
        return {
            "field": field,
            "change_type": "field_removed",
            "old_value": old_clause,
            "new_value": None,
            "compatible": False,
            "severity": "BREAKING",
            "description": f"Field '{field}' removed — consumers that read this field will break.",
        }

    # Both exist — compare clauses
    old_type = old_clause.get("type")
    new_type = new_clause.get("type")
    if old_type != new_type:
        return {
            "field": field,
            "change_type": "type_changed",
            "old_value": old_type,
            "new_value": new_type,
            "compatible": False,
            "severity": "BREAKING",
            "description": (
                f"Type of '{field}' changed from '{old_type}' to '{new_type}' — "
                "deserialization will break downstream."
            ),
        }

    # minimum / maximum changed — MUST catch confidence 0.0-1.0 → 0-100
    old_min = old_clause.get("minimum")
    new_min = new_clause.get("minimum")
    old_max = old_clause.get("maximum")
    new_max = new_clause.get("maximum")

    range_changed = (old_min != new_min) or (old_max != new_max)
    if range_changed:
        # Detect narrow-type scale change (e.g. float 0.0–1.0 → 0–100).
        # If one bound set is a unit range [0, 1] and the other is not, this is
        # a catastrophic scale change — classify as CRITICAL breaking.
        def _is_unit_range(mn, mx) -> bool:
            try:
                return float(mn) >= 0.0 and float(mx) <= 1.0
            except (TypeError, ValueError):
                return False

        old_unit = _is_unit_range(old_min, old_max)
        new_unit = _is_unit_range(new_min, new_max)
        is_scale_change = old_unit != new_unit  # one side is unit-range, the other is not

        severity = "CRITICAL" if is_scale_change else "BREAKING"
        extra = (
            " CRITICAL: scale change between unit range (0.0–1.0) and non-unit range"
            " — existing values will be 100× too large or too small."
            if is_scale_change else ""
        )
        return {
            "field": field,
            "change_type": "range_changed",
            "old_value": {"minimum": old_min, "maximum": old_max},
            "new_value": {"minimum": new_min, "maximum": new_max},
            "compatible": False,
            "severity": severity,
            "description": (
                f"Range of '{field}' changed from [{old_min}, {old_max}] "
                f"to [{new_min}, {new_max}] — consumers relying on the previous "
                f"range constraint will receive out-of-range values.{extra}"
            ),
        }

    # pattern changed
    old_pattern = old_clause.get("pattern")
    new_pattern = new_clause.get("pattern")
    if old_pattern != new_pattern and (old_pattern is not None or new_pattern is not None):
        compatible, description = _classify_pattern_change(field, old_pattern, new_pattern)
        return {
            "field": field,
            "change_type": "pattern_changed",
            "old_value": old_pattern,
            "new_value": new_pattern,
            "compatible": compatible,
            "severity": "COMPATIBLE" if compatible else "BREAKING",
            "description": description,
        }

    # enum values
    old_enum = set(old_clause.get("enum") or [])
    new_enum = set(new_clause.get("enum") or [])
    if old_enum or new_enum:
        removed = old_enum - new_enum
        added = new_enum - old_enum
        if removed:
            return {
                "field": field,
                "change_type": "enum_values_removed",
                "old_value": sorted(old_enum),
                "new_value": sorted(new_enum),
                "compatible": False,
                "severity": "BREAKING",
                "description": (
                    f"Enum values removed from '{field}': {sorted(removed)}. "
                    "Existing data using removed values will fail validation."
                ),
            }
        if added:
            return {
                "field": field,
                "change_type": "enum_values_added",
                "old_value": sorted(old_enum),
                "new_value": sorted(new_enum),
                "compatible": True,
                "severity": "COMPATIBLE",
                "description": (
                    f"Enum values added to '{field}': {sorted(added)} — backward compatible."
                ),
            }

    # No material change
    return {
        "field": field,
        "change_type": "no_change",
        "old_value": old_clause,
        "new_value": new_clause,
        "compatible": True,
        "severity": "COMPATIBLE",
        "description": f"No material change to '{field}'.",
    }


# ---------------------------------------------------------------------------
# Schema diff
# ---------------------------------------------------------------------------

def diff_schemas(previous_doc: dict, current_doc: dict) -> list[dict]:
    """
    Compare the schema sections of two contract documents.
    Returns a list of change dicts (one per changed field).
    """
    prev_schema = previous_doc.get("schema") or {}
    curr_schema = current_doc.get("schema") or {}

    all_fields = set(prev_schema.keys()) | set(curr_schema.keys())
    diffs = []

    for field in sorted(all_fields):
        old_clause = prev_schema.get(field)
        new_clause = curr_schema.get(field)

        change = classify_change(field, old_clause, new_clause)
        if change["change_type"] != "no_change":
            diffs.append(change)

    return diffs


# ---------------------------------------------------------------------------
# Migration report
# ---------------------------------------------------------------------------

def generate_migration_report(
    diffs: list[dict],
    contract_id: str,
    registry_path: str,
    previous_filename: str,
    current_filename: str,
) -> dict:
    """
    Augment the diff list with subscriber impact and produce the full output document.
    """
    # Load registry
    registry_path = Path(registry_path)
    subscriptions = []
    if registry_path.exists():
        with registry_path.open() as fh:
            reg = yaml.safe_load(fh)
        subscriptions = [
            s for s in (reg.get("subscriptions") or [])
            if s.get("contract_id") == contract_id
        ]

    breaking_diffs = [d for d in diffs if not d["compatible"]]
    compatible_diffs = [d for d in diffs if d["compatible"]]

    # Map breaking fields → which subscribers care
    affected_subscribers = []
    for sub in subscriptions:
        breaking_fields_for_sub = sub.get("breaking_fields") or []
        impacted_fields = []
        for bf in breaking_fields_for_sub:
            bf_field = bf.get("field", "")
            for diff in breaking_diffs:
                # Match on exact field name or prefix (handles flattened names)
                diff_field = diff["field"]
                if bf_field == diff_field or diff_field.endswith(bf_field.replace(".", "_")):
                    impacted_fields.append({
                        "field": diff_field,
                        "registry_field": bf_field,
                        "reason": bf.get("reason", ""),
                        "change_type": diff["change_type"],
                        "description": diff["description"],
                    })
        if impacted_fields:
            affected_subscribers.append({
                "subscriber_id": sub["subscriber_id"],
                "contact": sub.get("contact", ""),
                "validation_mode": sub.get("validation_mode", "AUDIT"),
                "impacted_fields": impacted_fields,
            })

    # Migration checklist
    checklist = []

    # Step 1 — notify subscribers
    if affected_subscribers:
        notify_items = [
            f"Notify {s['subscriber_id']} ({s['contact']}) — "
            f"validation_mode={s['validation_mode']}"
            for s in affected_subscribers
        ]
        checklist.append({
            "step": 1,
            "action": "Notify affected subscribers before deploying the change",
            "items": notify_items,
        })

    # Step 2 — describe code changes needed
    code_change_items = []
    for diff in breaking_diffs:
        field = diff["field"]
        ctype = diff["change_type"]
        if ctype == "range_changed":
            old_r = diff["old_value"]
            new_r = diff["new_value"]
            code_change_items.append(
                f"Revert range of '{field}' from "
                f"[{new_r['minimum']}, {new_r['maximum']}] back to "
                f"[{old_r['minimum']}, {old_r['maximum']}], OR update all consumers "
                f"to accept the new range."
            )
        elif ctype == "type_changed":
            code_change_items.append(
                f"Revert type of '{field}' from '{diff['new_value']}' back to "
                f"'{diff['old_value']}', OR update all consumers to handle the new type."
            )
        elif ctype == "field_removed":
            code_change_items.append(
                f"Restore field '{field}' or complete a deprecation cycle first "
                f"(minimum 1 sprint notice to consumers)."
            )
        elif ctype == "field_added":
            code_change_items.append(
                f"Ensure all consumers handle the new required field '{field}'."
            )
        elif ctype == "enum_values_removed":
            removed = set(diff["old_value"]) - set(diff["new_value"])
            code_change_items.append(
                f"Restore removed enum values {sorted(removed)} for '{field}', "
                "or migrate all existing data to use a supported value."
            )
    if code_change_items:
        checklist.append({
            "step": 2,
            "action": "Apply or revert the following code changes",
            "items": code_change_items,
        })

    # Step 3 — deprecation reminder
    if any(d["change_type"] == "field_removed" for d in breaking_diffs):
        checklist.append({
            "step": 3,
            "action": "Deprecation period",
            "items": [
                "Minimum 1 sprint (≥1 week) must pass between deprecation announcement "
                "and field removal. Do not skip this step."
            ],
        })

    # Rollback plan
    rollback_plan = (
        f"To roll back, restore snapshot {previous_filename}. "
        f"Copy schema_snapshots/{contract_id}/{previous_filename} over "
        f"the generated contract in generated_contracts/ and re-run the ValidationRunner."
    )

    # Verdict
    if not diffs:
        verdict = "NO_CHANGE"
    elif breaking_diffs:
        verdict = "BREAKING"
    else:
        verdict = "COMPATIBLE"

    return {
        "contract_id": contract_id,
        "analyzed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "previous_snapshot": previous_filename,
        "current_snapshot": current_filename,
        "total_changes": len(diffs),
        "breaking_changes": len(breaking_diffs),
        "compatible_changes": len(compatible_diffs),
        "compatibility_verdict": verdict,
        "diffs": diffs,
        "migration_checklist": checklist,
        "rollback_plan": rollback_plan,
        "affected_subscribers": affected_subscribers,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SchemaEvolutionAnalyzer")
    parser.add_argument("--contract-id", required=True, help="Contract identifier string")
    parser.add_argument(
        "--since",
        default="7 days ago",
        help="Time filter string (display only — always diffs the 2 most recent snapshots)",
    )
    parser.add_argument("--output", required=True, help="Path to write schema evolution JSON")
    args = parser.parse_args()

    print(f"SchemaEvolutionAnalyzer: contract_id={args.contract_id}, since='{args.since}'")
    print("(--since is used for display only; always diffing the 2 most recent snapshots)")

    previous_doc, previous_filename, current_doc, current_filename = load_snapshots(
        args.contract_id
    )

    print(f"  previous: {previous_filename}")
    print(f"  current:  {current_filename}")

    diffs = diff_schemas(previous_doc, current_doc)

    report = generate_migration_report(
        diffs,
        args.contract_id,
        "contract_registry/subscriptions.yaml",
        previous_filename,
        current_filename,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(report, fh, indent=2)

    verdict = report["compatibility_verdict"]
    breaking = report["breaking_changes"]
    total = report["total_changes"]
    print(
        f"\nResult: {verdict} — {breaking} breaking change(s) out of {total} total. "
        f"Report written to {args.output}"
    )
    if breaking:
        sys.exit(1)


if __name__ == "__main__":
    main()
