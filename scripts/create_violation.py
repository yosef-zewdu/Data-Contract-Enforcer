"""
create_violation.py
===================
Canonical violation injection script (CLAUDE.md §Violation Injection).

Reads  : outputs/week3/extractions.jsonl
Writes : outputs/week3/extractions_violated.jsonl

For every fact in extracted_facts[], multiplies confidence by 100:
    e.g. 0.87  →  87.0

Also stamps each top-level record with:
    injection_note: true
    injected_at:    <ISO 8601 UTC timestamp>

Running ValidationRunner against the violated file must produce:
  • FAIL on the range check  (max <= 1.0 violated)
  • FAIL on the statistical drift check  (mean shifts ~0.87 → ~87.0, > 3 stddev)

If only the range check fires, the statistical drift check is broken.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("outputs/week3/extractions.jsonl")
DEST   = Path("outputs/week3/extractions_violated.jsonl")


def main() -> int:
    if not SOURCE.exists():
        print(f"ERROR: source not found: {SOURCE}", file=sys.stderr)
        return 1

    records: list[dict] = []
    with SOURCE.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print(f"ERROR: source file is empty: {SOURCE}", file=sys.stderr)
        return 1

    injected_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Collect confidence values before and after for the summary
    original_confidences: list[float] = []
    new_confidences: list[float] = []
    modified_record_count = 0

    violated: list[dict] = []
    for record in records:
        rec = dict(record)

        facts = rec.get("extracted_facts")
        if isinstance(facts, list) and facts:
            modified_facts = []
            record_modified = False
            for fact in facts:
                f = dict(fact)
                if "confidence" in f and isinstance(f["confidence"], (int, float)):
                    original_confidences.append(float(f["confidence"]))
                    f["confidence"] = round(float(f["confidence"]) * 100, 6)
                    new_confidences.append(f["confidence"])
                    record_modified = True
                modified_facts.append(f)
            rec["extracted_facts"] = modified_facts
            if record_modified:
                modified_record_count += 1

        # CLAUDE.md: injected violations MUST carry these top-level fields
        rec["injection_note"] = True
        rec["injected_at"]    = injected_at

        violated.append(rec)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("w", encoding="utf-8") as fh:
        for rec in violated:
            fh.write(json.dumps(rec) + "\n")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"Source : {SOURCE}  ({len(records)} records)")
    print(f"Output : {DEST}")
    print(f"Records modified : {modified_record_count} / {len(records)}")
    if original_confidences:
        orig_min  = min(original_confidences)
        orig_max  = max(original_confidences)
        new_min   = min(new_confidences)
        new_max   = max(new_confidences)
        print(f"Original confidence range : [{orig_min:.4f}, {orig_max:.4f}]")
        print(f"New      confidence range : [{new_min:.4f}, {new_max:.4f}]")
        print(
            "Violation injected: confidence scaled ×100 "
            "(0.0–1.0 → 0–100). "
            "Range check and statistical drift check should both FAIL."
        )
    print(f"injection_note=true, injected_at={injected_at}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
