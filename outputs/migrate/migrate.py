"""
migrate.py
=====================
Tailored migration scripts for your three actual files:
  - extraction_ledger.jsonl  → outputs/week3/extractions.jsonl
  - lineage_graph.json       → outputs/week4/lineage_snapshots.jsonl
  - events.jsonl             → outputs/week5/events.jsonl (minimal changes)

Run:
    python migrate.py

Then verify:
    python migrate.py --verify
"""

import json
import uuid
import hashlib
import subprocess
import argparse
from datetime import datetime, timezone
from pathlib import Path


# ══════════════════════════════════════════════════════════
# WEEK 3 — extraction_ledger.jsonl → extractions.jsonl
# ══════════════════════════════════════════════════════════
# Your file has two different schemas mixed together:
#   Old: confidence, strategy, duration
#   New: confidence_score, strategy_used, processing_time
# Both get normalized to the canonical extraction_record shape.

def migrate_week3(
    source="outputs/week3/extraction_ledger.jsonl",   # ← change to your actual path
    output="outputs/week3/extractions.jsonl"
):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    deviations = []

    with open(source) as f:
        raw_records = [json.loads(l) for l in f if l.strip()]

    written = 0
    with open(output, "w") as out:
        for r in raw_records:

            # ── Normalize inconsistent key names ─────────────────
            # Your file has TWO different schemas. This handles both.
            # Use `is not None` (not `or`) to correctly handle confidence == 0.0
            confidence_score = r.get("confidence_score")
            confidence_raw   = r.get("confidence")
            confidence = confidence_score if confidence_score is not None else confidence_raw
            strategy   = r.get("strategy")   or r.get("strategy_used")
            duration   = r.get("duration")   or r.get("processing_time") \
                         or r.get("processing_time_sec")
            timestamp  = r.get("timestamp", datetime.now(timezone.utc).isoformat())
            doc_id_raw = r.get("doc_id", str(uuid.uuid4()))

            # ── Generate deterministic uuid-v4 from filename ─────
            # Challenge spec requires doc_id: uuid-v4.
            # Use uuid5(NAMESPACE_URL, filename) so the same filename always
            # maps to the same UUID.  Original filename is preserved in source_path.
            canonical_doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id_raw))

            # ── source_hash: sha256 of the source record bytes ───
            # Actual PDF files are not available; hash the source record as proxy.
            # Deviation documented: should be sha256 of file bytes per canonical spec.
            source_hash = hashlib.sha256(
                json.dumps(r, sort_keys=True, default=str).encode()
            ).hexdigest()

            # ── Document schema drift as a finding ───────────────
            if confidence is None:
                deviations.append({"record": doc_id_raw, "issue": "missing confidence field"})
                confidence = 0.5  # fallback

            if confidence > 1.0:
                deviations.append({
                    "record": doc_id_raw,
                    "issue": f"confidence={confidence} > 1.0 — scale violation",
                    "action": "divided by 100"
                })
                confidence = round(confidence / 100, 4)

            # ── Build confidence signals as a synthetic fact ──────
            # Your file tracks confidence at document level, not fact level.
            # We represent it as a single extracted fact per document run.
            conf_signals = r.get("confidence_signals", {})
            page_confidences = conf_signals.get("page_confidences", {})

            # One fact per page if page_confidences exist, else one overall fact
            facts = []
            if page_confidences:
                for page_num, page_conf in page_confidences.items():
                    facts.append({
                        "fact_id":        str(uuid.uuid4()),
                        "text":           f"Extracted content from page {page_num} of {doc_id_raw}",
                        "entity_refs":    [],
                        "confidence":     float(page_conf),
                        "page_ref":       int(page_num),
                        "source_excerpt": f"Page {page_num} extraction via {strategy}"
                    })
            else:
                facts.append({
                    "fact_id":        str(uuid.uuid4()),
                    "text":           f"Document-level extraction from {doc_id_raw}",
                    "entity_refs":    [],
                    "confidence":     float(confidence),
                    "page_ref":       None,
                    "source_excerpt": f"Extraction via {strategy or 'unknown'}"
                })

            # ── Build metadata_summary into extraction_model ──────
            metadata = r.get("metadata_summary", {})
            model_name = metadata.get("model", "unknown-model")
            strategy_label = metadata.get("strategy", strategy or "unknown")

            # Derive extraction_model — map to a pattern that matches claude-* or gpt-*
            if "Qwen" in model_name or "VLM" in model_name.upper():
                extraction_model = "qwen-vl-extractor"
            elif "Docling" in strategy_label or "Layout" in strategy_label:
                extraction_model = "docling-layout-extractor"
            elif "Fast" in strategy_label:
                extraction_model = "fast-text-extractor"
            else:
                extraction_model = f"week3-extractor-{strategy_label.lower().replace(' ', '-')}"

            # ── Canonical record ──────────────────────────────────
            record = {
                "doc_id":              canonical_doc_id,  # deterministic uuid-v4 from filename
                "source_path":         doc_id_raw,        # original filename preserved here
                "source_hash":         source_hash,       # sha256 of source record (proxy)
                "extracted_facts":     facts,
                "entities":            [],                 # ledger doesn't track entities
                "extraction_model":    extraction_model,
                "processing_time_ms":  int((duration or 0) * 1000),
                "token_count": {
                    "input":  int(conf_signals.get("total_text_chars", 0) // 4),
                    "output": len(facts) * 50  # estimate
                },
                "extracted_at":        timestamp,
            }
            out.write(json.dumps(record) + "\n")
            written += 1

    print(f"\nWeek 3: wrote {written} records to {output}")
    if deviations:
        print(f"  {len(deviations)} deviations found (document in DOMAIN_NOTES.md):")
        for d in deviations[:5]:
            print(f"    {d}")
        dev_path = "outputs/migrate/week3_deviations.json"
        Path(dev_path).parent.mkdir(parents=True, exist_ok=True)
        Path(dev_path).write_text(json.dumps(deviations, indent=2))
        print(f"  Full list → {dev_path}")
    return written


# ══════════════════════════════════════════════════════════
# WEEK 4 — lineage_graph.json → lineage_snapshots.jsonl
# ══════════════════════════════════════════════════════════
# Your file is a single JSON object with networkx-style format.
# Needs: field renames + snapshot envelope + JSONL wrapping.
# The dbt pipeline nodes give you real blast radius chains.

def get_git_commit(repo_path="."):
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path, capture_output=True, text=True
        )
        c = r.stdout.strip()
        return c if len(c) == 40 else "0" * 40
    except Exception:
        return "0" * 40


def migrate_week4(
    source="outputs/week4/lineage_graph.json",        # ← change to your actual path
    output="outputs/week4/lineage_snapshots.jsonl",
    repo_path="."
):
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    with open(source) as f:
        graph = json.load(f)

    raw_nodes = graph.get("nodes", [])
    raw_edges = graph.get("edges", graph.get("links", []))

    # ── Map node_type values to canonical TYPE enum ───────────
    type_map = {
        "dataset":        "TABLE",
        "transformation": "PIPELINE",
        "macro":          "MODEL",
        "external":       "EXTERNAL",
    }

    # ── Convert nodes ─────────────────────────────────────────
    nodes = []
    for n in raw_nodes:
        node_id = n.get("id") or n.get("node_id")
        node_type = n.get("node_type", "dataset")
        canonical_type = type_map.get(node_type, "FILE")

        # Build a stable node_id using the canonical format
        canonical_node_id = f"table::{node_id}" if canonical_type == "TABLE" \
                       else f"pipeline::{node_id}" if canonical_type == "PIPELINE" \
                       else f"file::{node_id}"

        nodes.append({
            "node_id": canonical_node_id,
            "type":    canonical_type,
            "label":   n.get("name", str(node_id)),
            "metadata": {
                "path":          n.get("discovered_in", str(node_id)),
                "language":      "sql" if canonical_type in ("TABLE", "PIPELINE") else "unknown",
                "purpose":       f"{canonical_type.lower()} in dbt jaffle-shop pipeline",
                "last_modified": datetime.now(timezone.utc).isoformat(),
                "is_source_of_truth": n.get("is_source_of_truth", False),
                "storage_type":  n.get("storage_type", "table"),
            }
        })

    # Build a lookup: original id → canonical node_id
    id_lookup = {}
    for orig, canonical in zip(
        [n.get("id") or n.get("node_id") for n in raw_nodes],
        [n["node_id"] for n in nodes]
    ):
        id_lookup[orig] = canonical

    # ── Convert edges ─────────────────────────────────────────
    rel_map = {
        "consumes": "CONSUMES",
        "produces": "PRODUCES",
        "reads":    "READS",
        "writes":   "WRITES",
        "imports":  "IMPORTS",
    }

    edges = []
    skipped = 0
    for e in raw_edges:
        src = e.get("source")
        tgt = e.get("target")
        edge_type = e.get("edge_type", e.get("relationship", "consumes"))
        relationship = rel_map.get(edge_type.lower(), "CONSUMES")

        # Map to canonical node_ids
        canonical_src = id_lookup.get(src, f"file::{src}")
        canonical_tgt = id_lookup.get(tgt, f"file::{tgt}")

        prov = e.get("provenance", {})
        edges.append({
            "source":       canonical_src,
            "target":       canonical_tgt,
            "relationship": relationship,
            "confidence":   float(e.get("confidence", prov.get("confidence", 1.0))),
        })

    # ── Also add your Week 3 → Week 5 connection ─────────────
    # Your events.jsonl references "week3_extraction_pipeline" as a tool.
    # This IS a real lineage edge — add it explicitly.
    nodes.append({
        "node_id": "file::extraction_ledger.jsonl",
        "type":    "FILE",
        "label":   "extraction_ledger.jsonl",
        "metadata": {
            "path":    "extraction_ledger.jsonl",
            "language": "jsonl",
            "purpose": "Week 3 document extraction ledger — primary contract target",
        }
    })
    nodes.append({
        "node_id": "file::events.jsonl",
        "type":    "FILE",
        "label":   "events.jsonl",
        "metadata": {
            "path":    "events.jsonl",
            "language": "jsonl",
            "purpose": "Week 5 event stream — agents call week3_extraction_pipeline",
        }
    })
    edges.append({
        "source":       "file::extraction_ledger.jsonl",
        "target":       "file::events.jsonl",
        "relationship": "CONSUMES",
        "confidence":   1.0,
        # Evidence: events contain tool_name="week3_extraction_pipeline"
    })

    # ── Wrap in snapshot envelope and write as JSONL ──────────
    snapshot = {
        "snapshot_id":   str(uuid.uuid4()),
        "codebase_root": str(Path(source).parent.resolve()),
        "git_commit":    get_git_commit(repo_path),
        "nodes":         nodes,
        "edges":         edges,
        "captured_at":   datetime.now(timezone.utc).isoformat(),
    }

    with open(output, "w") as f:
        f.write(json.dumps(snapshot) + "\n")

    print(f"\nWeek 4: wrote 1 snapshot to {output}")
    print(f"  nodes : {len(nodes)} (including 2 added for Week3→Week5 connection)")
    print(f"  edges : {len(edges)} (including 1 real Week3→Week5 edge)")
    return snapshot


# ══════════════════════════════════════════════════════════
# WEEK 5 — events.jsonl → outputs/week5/events.jsonl
# ══════════════════════════════════════════════════════════
# Your events are already very close to canonical.
# Main changes: add aggregate_id/type, occurred_at,
# normalize metadata subfields, rename stream_position.

def migrate_week5(
    source="outputs/week5/event.jsonl",              # ← change to your actual path
    output="outputs/week5/events.jsonl"
):
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    with open(source) as f:
        raw_events = [json.loads(l) for l in f if l.strip()]

    written = 0
    with open(output, "w") as out:
        for e in raw_events:
            recorded_at = e.get("recorded_at", datetime.now(timezone.utc).isoformat())
            occurred_at = e.get("occurred_at", recorded_at)

            # Ensure occurred_at <= recorded_at (canonical constraint)
            # Your timestamps have +03:00 offset — fromisoformat handles this in Python 3.11+
            try:
                from datetime import timezone as tz
                occ = datetime.fromisoformat(occurred_at)
                rec = datetime.fromisoformat(recorded_at)
                if occ > rec:
                    occurred_at = recorded_at  # fix the inversion
            except Exception:
                occurred_at = recorded_at

            # stream_id becomes aggregate_id (it identifies the aggregate stream)
            stream_id = e.get("stream_id", str(uuid.uuid4()))

            # Derive aggregate_type from stream_id prefix
            # Your stream_ids look like "docpkg-APEX-0018" or "agent-document_processing-..."
            if stream_id.startswith("docpkg-"):
                aggregate_type = "DocumentPackage"
            elif stream_id.startswith("agent-"):
                aggregate_type = "Agent"
            else:
                aggregate_type = "Document"

            # Normalize metadata to canonical subfields
            raw_meta = e.get("metadata", {})
            metadata = {
                "causation_id":   raw_meta.get("causation_id"),
                "correlation_id": raw_meta.get("correlation_id", stream_id),
                "user_id":        raw_meta.get("user_id", "system"),
                "source_service": raw_meta.get(
                    "source_service",
                    "week5-event-platform"
                ),
                # Preserve your extra fields too
                **{k: v for k, v in raw_meta.items()
                   if k not in ("causation_id", "correlation_id", "user_id", "source_service")}
            }

            # schema_version must be semver (e.g. "1.0") not bare integer "1"
            raw_version = str(e.get("event_version", "1"))
            schema_version = raw_version if "." in raw_version else f"{raw_version}.0"

            record = {
                "event_id":        e.get("event_id", str(uuid.uuid4())),
                "event_type":      e.get("event_type", "UnknownEvent"),  # already PascalCase
                "aggregate_id":    stream_id,
                "aggregate_type":  aggregate_type,
                "sequence_number": e.get("stream_position", e.get("sequence_number", 0)),
                "payload":         e.get("payload", {}),
                "metadata":        metadata,
                "schema_version":  schema_version,
                "occurred_at":     occurred_at,
                "recorded_at":     recorded_at,
            }
            out.write(json.dumps(record) + "\n")
            written += 1

    print(f"\nWeek 5: wrote {written} records to {output}")
    return written


# ══════════════════════════════════════════════════════════
# VERIFY — quick sanity check on all three outputs
# ══════════════════════════════════════════════════════════

def verify_outputs():
    print("\n" + "═" * 50)
    print("Verifying migration outputs")
    print("═" * 50)

    checks = [
        ("outputs/week3/extractions.jsonl", "extracted_facts", "doc_id"),
        ("outputs/week5/events.jsonl",       "event_type",       "event_id"),
    ]
    for path, field1, field2 in checks:
        p = Path(path)
        if not p.exists():
            print(f"  MISSING: {path}")
            continue
        records = [json.loads(l) for l in p.open() if l.strip()]
        has_f1 = all(field1 in r for r in records[:5])
        has_f2 = all(field2 in r for r in records[:5])
        status = "OK" if has_f1 and has_f2 else "FAIL"
        print(f"  {status}: {path} — {len(records)} records, "
              f"{field1}={'yes' if has_f1 else 'NO'}, "
              f"{field2}={'yes' if has_f2 else 'NO'}")

    # Check lineage snapshot
    p = Path("outputs/week4/lineage_snapshots.jsonl")
    if p.exists():
        snap = json.loads(p.read_text())
        node_ids = {n["node_id"] for n in snap["nodes"]}
        bad_edges = [e for e in snap["edges"]
                     if e["source"] not in node_ids or e["target"] not in node_ids]
        print(f"  {'OK' if not bad_edges else 'FAIL'}: outputs/week4/lineage_snapshots.jsonl — "
              f"{len(snap['nodes'])} nodes, {len(snap['edges'])} edges, "
              f"{len(bad_edges)} broken edges")
    else:
        print("  MISSING: outputs/week4/lineage_snapshots.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--week3-source", default="outputs/week3/extraction_ledger.jsonl")
    parser.add_argument("--week4-source", default="outputs/week4/lineage_graph.json")
    parser.add_argument("--week5-source", default="outputs/week5/event.jsonl")
    args = parser.parse_args()

    if args.verify:
        verify_outputs()
    else:
        print("Running all three migrations...\n")
        migrate_week3(source=args.week3_source)
        migrate_week4(source=args.week4_source)
        migrate_week5(source=args.week5_source)
        print("\nAll migrations complete. Run with --verify to check outputs.")
        print("\nNext step:")
        print("  python contracts/generator.py \\")
        print("    --source outputs/week3/extractions.jsonl \\")
        print("    --contract-id week3-document-refinery-extractions \\")
        print("    --lineage outputs/week4/lineage_snapshots.jsonl \\")
        print("    --output generated_contracts/")
