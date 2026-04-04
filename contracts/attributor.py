"""
contracts/attributor.py
=======================
ViolationAttributor — 4-step attribution pipeline.

For each FAIL in a validation report:
  Step 1  registry_blast_radius()     — who is affected (PRIMARY SOURCE)
  Step 2  compute_transitive_depth()  — lineage enrichment (depth/nodes)
  Step 3  get_recent_commits()        — git blame in the PRODUCER repo
          score_candidates()          — rank commits by recency + proximity
  Step 4  write_violation()           — append to JSONL matching CLAUDE.md schema

Key rules from CLAUDE.md:
  • blast_radius.source is ALWAYS "registry" — never "lineage_graph"
  • Git cwd MUST be codebase_root from the lineage snapshot (producer repo),
    NOT the enforcer repo directory
  • confidence_score = max(0, round(1.0 - days_since*0.1 - hops*0.2, 3))
  • Injected violations carry injection_note: true at top level

CLI (matches CLAUDE.md exactly):
    python contracts/attributor.py \\
      --violation validation_reports/violated.json \\
      --lineage outputs/week4/lineage_snapshots.jsonl \\
      --registry contract_registry/subscriptions.yaml \\
      --output violation_log/violations.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Registry blast radius  (PRIMARY SOURCE)
# ─────────────────────────────────────────────────────────────────────────────

def registry_blast_radius(
    contract_id:   str,
    failing_field: str,
    registry_path: str,
) -> list[dict]:
    """
    Return every registry subscriber affected by a violation in failing_field.

    Matching logic:
      1. subscription.contract_id == contract_id
      2. Any breaking_fields[].field "matches" failing_field:
           - Exact match after normalising dots→underscores
           - OR the normalised registry field is a prefix of failing_field
             (so "extracted_facts" matches "extracted_facts_confidence")
           - OR failing_field is a prefix of the normalised registry field

    Returns list of {subscriber_id, contact, validation_mode, reason}.
    blast_radius.source in the output is ALWAYS "registry" — never "lineage_graph".
    """
    with open(registry_path, encoding="utf-8") as fh:
        registry = yaml.safe_load(fh) or {}

    # Normalise failing_field: lower-case, treat both _ and . as separators
    def _norm(s: str) -> str:
        return s.lower().replace(".", "_")

    ff_norm = _norm(failing_field)

    subscribers: list[dict] = []
    for sub in registry.get("subscriptions", []):
        if sub.get("contract_id") != contract_id:
            continue
        for bf in sub.get("breaking_fields", []):
            field_norm = _norm(bf.get("field", ""))
            if (
                field_norm == ff_norm
                or ff_norm.startswith(field_norm)
                or field_norm.startswith(ff_norm)
            ):
                subscribers.append({
                    "subscriber_id":   sub["subscriber_id"],
                    "contact":         sub.get("contact", ""),
                    "validation_mode": sub.get("validation_mode", "AUDIT"),
                    "reason":          bf.get("reason", ""),
                })
                break  # one match per subscription is enough

    return subscribers


# ─────────────────────────────────────────────────────────────────────────────
# Step 1b — Upstream traversal (reverse-edge BFS to identify producer nodes)
# ─────────────────────────────────────────────────────────────────────────────

def upstream_traverse(
    contract_id: str,
    snapshot:    dict,
    max_depth:   int = 3,
) -> dict:
    """
    Reverse-edge BFS from the output artifact node for contract_id back to
    the nodes that produced it.

    Algorithm:
      1. Build a reverse adjacency map: for every PRODUCES or WRITES edge
         (source → target), record target → source so we can walk backwards.
      2. Identify the seed node — the lineage node that represents the data
         output being validated.  Preference order:
           a. FILE nodes whose path/node_id contains contract keywords AND
              looks like an output artifact (outputs/, .jsonl, the week stem).
           b. Any node containing contract keywords.
           c. None — caller falls back to _find_producer_node heuristic.
      3. BFS upstream (following reverse edges) up to max_depth hops.
      4. Return producer_nodes (all reachable upstream nodes, seed excluded),
         traversal_hops (max depth reached), and seed_node.

    This is the authoritative source for producer file identification.
    _find_producer_node is kept only as a fallback when the graph has no
    PRODUCES/WRITES edges leading to the seed.
    """
    _UPSTREAM_RELS = {"PRODUCES", "WRITES"}

    nodes = snapshot.get("nodes", [])
    edges = snapshot.get("edges", [])

    # Build reverse adjacency: target_node_id → [source_node_id, ...]
    reverse_adj: dict[str, list[str]] = {}
    for edge in edges:
        if edge.get("relationship") in _UPSTREAM_RELS:
            tgt = edge.get("target", "")
            src = edge.get("source", "")
            if tgt and src:
                reverse_adj.setdefault(tgt, []).append(src)

    # Keywords derived from contract_id (skip short segments like "week" alone)
    keywords = [s for s in contract_id.lower().split("-") if len(s) > 3]

    # Find seed node — the output artifact this contract describes
    seed_node: str | None = None

    # First pass: output-looking nodes (outputs/, .jsonl) matching keywords
    for n in nodes:
        nid  = n.get("node_id", "").lower()
        path = n.get("metadata", {}).get("path", "").lower()
        combined = nid + " " + path
        if any(kw in combined for kw in keywords):
            if ("output" in combined or ".jsonl" in combined
                    or "extract" in combined or "event" in combined):
                seed_node = n["node_id"]
                break

    # Second pass: any node matching keywords
    if not seed_node:
        for n in nodes:
            nid = n.get("node_id", "").lower()
            if any(kw in nid for kw in keywords):
                seed_node = n["node_id"]
                break

    if not seed_node:
        return {"producer_nodes": [], "traversal_hops": 0, "seed_node": None}

    # BFS upstream via reversed PRODUCES/WRITES edges
    visited: dict[str, int] = {seed_node: 0}
    queue: deque[str] = deque([seed_node])

    while queue:
        current       = queue.popleft()
        current_depth = visited[current]
        if current_depth >= max_depth:
            continue
        for upstream_node in reverse_adj.get(current, []):
            if upstream_node not in visited:
                visited[upstream_node] = current_depth + 1
                queue.append(upstream_node)

    producer_nodes = [nid for nid, d in visited.items() if d > 0]
    max_hops       = max(visited.values()) if len(visited) > 1 else 0

    return {
        "producer_nodes": producer_nodes,
        "traversal_hops": max_hops,
        "seed_node":      seed_node,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Lineage transitive depth  (ENRICHMENT ONLY)
# ─────────────────────────────────────────────────────────────────────────────

def compute_transitive_depth(
    producer_node_id: str,
    lineage_path:     str,
    max_depth:        int = 2,
) -> dict:
    """
    BFS from producer_node_id through PRODUCES, WRITES, CONSUMES edges.

    Returns:
      {
        "direct":    [node_ids at depth 1],
        "transitive":[node_ids at depth > 1 (up to max_depth)],
        "max_depth": int,
      }

    If producer_node_id is not in the snapshot, prints a warning and returns
    empty lists.  Does not raise.
    """
    empty = {"direct": [], "transitive": [], "max_depth": 0}

    # Load the last non-empty line (most recent snapshot)
    last_snapshot: dict | None = None
    with open(lineage_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                last_snapshot = json.loads(line)
    if not last_snapshot:
        print(f"  WARNING: {lineage_path} is empty — skipping lineage enrichment",
              file=sys.stderr)
        return empty

    nodes = {n["node_id"] for n in last_snapshot.get("nodes", [])}
    if producer_node_id not in nodes:
        print(
            f"  WARNING: producer_node_id '{producer_node_id}' not found in "
            f"lineage snapshot — skipping transitive depth",
            file=sys.stderr,
        )
        return empty

    # Build adjacency for the traversal edges
    _TRAVERSE = {"PRODUCES", "WRITES", "CONSUMES"}
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for edge in last_snapshot.get("edges", []):
        if edge.get("relationship") in _TRAVERSE:
            src = edge.get("source")
            tgt = edge.get("target")
            if src in adj and tgt in adj:
                adj[src].append(tgt)

    # BFS
    visited: dict[str, int] = {producer_node_id: 0}  # node_id → depth
    queue: deque[str] = deque([producer_node_id])

    while queue:
        current = queue.popleft()
        current_depth = visited[current]
        if current_depth >= max_depth:
            continue
        for neighbour in adj.get(current, []):
            if neighbour not in visited:
                visited[neighbour] = current_depth + 1
                queue.append(neighbour)

    direct     = [n for n, d in visited.items() if d == 1]
    transitive = [n for n, d in visited.items() if d > 1]
    reached_depth = max(visited.values()) if visited else 0

    return {
        "direct":    direct,
        "transitive": transitive,
        "max_depth": reached_depth,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Git blame for cause attribution
# ─────────────────────────────────────────────────────────────────────────────

_GIT_FORMAT = "%H|%ae|%ai|%s"   # hash | author_email | author_date_iso | subject


def is_tracked_by_git(file_path: str, repo_root: str) -> bool:
    """Return True if file_path is tracked by git in repo_root (not untracked/gitignored)."""
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", file_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def get_recent_commits(
    file_path: str,
    repo_root: str,
    days:      int = 14,
) -> list[dict]:
    """
    Return commits that touched file_path in the last `days` days.

    CRITICAL: cwd is ALWAYS repo_root (the producer repo from the lineage
    snapshot — NOT the enforcer repo).  Never use os.getcwd() here.

    If no commits found in the initial window, expands to 30 days.
    If still empty, returns a single synthetic "unknown" entry so the
    blame chain always has at least one candidate.

    Each entry: {commit_hash, author, commit_timestamp, commit_message}
    """
    def _run_git_log(since_days: int) -> list[dict]:
        cmd = [
            "git", "log",
            "--follow",
            f"--since={since_days} days ago",
            f"--format={_GIT_FORMAT}",
            "--",
            file_path,
        ]
        result = subprocess.run(
            cmd,
            cwd=repo_root,          # ← PRODUCER repo root, not enforcer
            capture_output=True,
            text=True,
        )
        entries: list[dict] = []
        for line in result.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", 3)
            if len(parts) < 4:
                continue
            commit_hash, author, ts, message = parts
            entries.append({
                "commit_hash":      commit_hash.strip(),
                "author":           author.strip(),
                "commit_timestamp": ts.strip(),
                "commit_message":   message.strip(),
            })
        return entries

    commits = _run_git_log(days)
    if not commits:
        commits = _run_git_log(180)
    if not commits:
        # Final fallback: most recent 10 commits on this file, no date filter
        cmd = [
            "git", "log",
            "--follow",
            "-10",
            f"--format={_GIT_FORMAT}",
            "--",
            file_path,
        ]
        result = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        for line in result.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", 3)
            if len(parts) < 4:
                continue
            commit_hash, author, ts, message = parts
            commits.append({
                "commit_hash":      commit_hash.strip(),
                "author":           author.strip(),
                "commit_timestamp": ts.strip(),
                "commit_message":   message.strip(),
            })
    if not commits:
        commits = [{
            "commit_hash":      "unknown",
            "author":           "unknown",
            "commit_timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit_message":   "No recent commits found in git history",
        }]
    return commits


def score_candidates(
    commits:           list[dict],
    violation_ts:      str,
    lineage_distance:  int = 1,
) -> list[dict]:
    """
    Compute confidence_score for each commit and return the top 5.

    Formula (CLAUDE.md rule 9):
        confidence_score = max(0.0, round(1.0 - (days_since * 0.1) - (hops * 0.2), 3))

    days_since  = days between commit_timestamp and violation_ts
    hops        = lineage_distance (producer → consumer hops)
    """
    try:
        violation_dt = datetime.fromisoformat(
            violation_ts.replace("Z", "+00:00")
        )
    except (ValueError, TypeError):
        violation_dt = datetime.now(tz=timezone.utc)

    scored: list[dict] = []
    for commit in commits:
        ts = commit.get("commit_timestamp", "")
        try:
            commit_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            # Ensure both are offset-aware
            if commit_dt.tzinfo is None:
                commit_dt = commit_dt.replace(tzinfo=timezone.utc)
            if violation_dt.tzinfo is None:
                violation_dt_aware = violation_dt.replace(tzinfo=timezone.utc)
            else:
                violation_dt_aware = violation_dt
            days_since = max(0.0, (violation_dt_aware - commit_dt).total_seconds() / 86400)
        except (ValueError, TypeError):
            days_since = 7.0  # conservative default if timestamp unparseable

        score = max(0.0, round(1.0 - (days_since * 0.1) - (lineage_distance * 0.2), 3))
        scored.append({**commit, "confidence_score": score})

    # Sort descending by score; top 5 only
    scored.sort(key=lambda x: x["confidence_score"], reverse=True)
    return scored[:5]


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Write violation log entry
# ─────────────────────────────────────────────────────────────────────────────

def write_violation(
    check_result:            dict,
    registry_blast:          list[dict],
    lineage_enrichment:      dict,
    blame_chain:             list[dict],
    out_path:                str,
    injection_note:          bool = False,
    records_failing_override: int | None = None,
) -> dict:
    """
    Build a violation log entry matching the CLAUDE.md schema exactly and
    append it as one JSON line to out_path.

    blast_radius.source is ALWAYS "registry".
    blame_chain entries include rank and file_path derived from the commit context.

    records_failing_override
        When provided, overrides check_result["records_failing"].
        Used to fix statistical_drift entries (which report 0 because the check
        is column-level) with the actual batch record count from the range check
        for the same field, or from the total snapshot record count.
    """
    # Resolve records_failing — drift checks report 0 at the check level;
    # the override supplies the correct batch-wide count.
    if records_failing_override is not None:
        records_failing = records_failing_override
    else:
        records_failing = check_result.get("records_failing", 0)

    # Ranked blame chain
    ranked_chain = []
    for rank, candidate in enumerate(blame_chain, start=1):
        ranked_chain.append({
            "rank":             rank,
            "file_path":        candidate.get("file_path", "unknown"),
            "commit_hash":      candidate.get("commit_hash", "unknown"),
            "author":           candidate.get("author", "unknown"),
            "commit_timestamp": candidate.get("commit_timestamp", ""),
            "commit_message":   candidate.get("commit_message", ""),
            "confidence_score": candidate.get("confidence_score", 0.0),
        })

    transitive_nodes = (
        lineage_enrichment.get("direct", [])
        + lineage_enrichment.get("transitive", [])
    )
    contamination_depth = (1 if registry_blast else 0) + lineage_enrichment.get("max_depth", 0)

    entry: dict[str, Any] = {
        "violation_id": str(uuid.uuid4()),
        "check_id":     check_result.get("check_id", ""),
        "detected_at":  datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blast_radius": {
            "source":              "registry",   # ALWAYS "registry" per CLAUDE.md rule 1
            "direct_subscribers":  registry_blast,
            "transitive_nodes":    transitive_nodes,
            "contamination_depth": contamination_depth,
            "note": (
                "direct_subscribers from registry; "
                "transitive_nodes from lineage graph enrichment"
            ),
        },
        "blame_chain":    ranked_chain,
        "records_failing": records_failing,
    }

    if injection_note:
        entry["injection_note"] = True

    return entry


# ─────────────────────────────────────────────────────────────────────────────
# Helpers used by main()
# ─────────────────────────────────────────────────────────────────────────────

def _load_lineage_snapshot(lineage_path: str) -> dict:
    """Return the last non-empty line of a JSONL as the current snapshot."""
    last: dict = {}
    with open(lineage_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                last = json.loads(line)
    return last


def _find_producer_node(contract_id: str, snapshot: dict) -> str | None:
    """
    Heuristic: find the lineage node most likely to be the producer for
    this contract.

    Tries (in order):
    1. FILE nodes whose node_id contains contract keywords
    2. Any node containing the first week-segment (e.g. "week3", "extract")
    3. None — caller will skip transitive depth gracefully
    """
    nodes = [n["node_id"] for n in snapshot.get("nodes", [])]
    if not nodes:
        return None

    # Extract keywords from contract_id segments (skip "week" prefix alone)
    keywords = [s for s in contract_id.lower().split("-") if len(s) > 3 and s != "week3"]

    for node_id in nodes:
        nid_lower = node_id.lower()
        if any(kw in nid_lower for kw in keywords):
            return node_id

    # Second pass: match "week3" or "extract" more broadly
    broad = contract_id.lower().split("-")[0]  # e.g. "week3"
    for node_id in nodes:
        if broad in node_id.lower():
            return node_id

    # FILE nodes first as a sensible fallback
    for node_id in nodes:
        if node_id.startswith("file::"):
            return node_id

    return nodes[0] if nodes else None


def _find_producer_files(check_result: dict, repo_root: str) -> list[str]:
    """
    Find Python source files in the producer repo that are most likely
    responsible for the failing field.

    Strategy:
    1. Derive keywords from check_result column_name
       (e.g. "extracted_facts_confidence" → ["extractor", "extraction", "confidence"])
    2. Walk src/ for .py files whose name or path matches a keyword
    3. Fall back to all .py files under src/ (excluding .venv and tests)
    4. Hard fallback: empty list — get_recent_commits will handle it gracefully
    """
    col = check_result.get("column_name", "")
    contract_id = check_result.get("_contract_id", "") or ""
    # Build keyword set from column name + contract_id segments only — no hardcoded domain terms
    col_segments = [s for s in col.replace("_", " ").split() if len(s) > 3]
    cid_segments = [s for s in contract_id.replace("-", " ").split() if len(s) > 3]
    keywords = {s.lower() for s in col_segments + cid_segments}

    root = Path(repo_root)
    src_dirs = [root / "src", root / "app", root]

    candidates: list[Path] = []
    for src_dir in src_dirs:
        if not src_dir.is_dir():
            continue
        for py_file in src_dir.rglob("*.py"):
            # Skip virtual environment and test directories
            parts = py_file.parts
            if any(skip in parts for skip in (".venv", "venv", "__pycache__")):
                continue
            if "test" in py_file.stem.lower():
                continue
            fname_lower = py_file.stem.lower()
            if any(kw in fname_lower for kw in keywords):
                candidates.append(py_file)

    # De-duplicate, make relative to repo_root
    seen: set[str] = set()
    result: list[str] = []
    for p in candidates:
        try:
            rel = str(p.relative_to(root))
        except ValueError:
            rel = str(p)
        if rel not in seen:
            seen.add(rel)
            result.append(rel)

    if not result:
        # Fallback: all non-test .py files in src/
        src = root / "src"
        if src.is_dir():
            for py_file in src.rglob("*.py"):
                parts = py_file.parts
                if any(skip in parts for skip in (".venv", "venv", "__pycache__")):
                    continue
                try:
                    rel = str(py_file.relative_to(root))
                except ValueError:
                    rel = str(py_file)
                result.append(rel)

    return result[:8]   # cap to avoid runaway git calls


# ─────────────────────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attribute violations from a validation report to git commits."
    )
    parser.add_argument("--violation", required=True,
                        help="Path to validation report JSON (output of runner.py)")
    parser.add_argument("--lineage", default=None,
                        help="Path to lineage_snapshots.jsonl (optional if registry has producer_repo)")
    parser.add_argument("--registry", required=True,
                        help="Path to subscriptions.yaml")
    parser.add_argument("--output", required=True,
                        help="Path to append violation log entries (JSONL)")
    args = parser.parse_args(argv)

    # ── Load validation report ────────────────────────────────────────────────
    with open(args.violation, encoding="utf-8") as fh:
        report = json.load(fh)

    contract_id = report.get("contract_id", "unknown")
    run_ts      = report.get("run_timestamp", datetime.now(tz=timezone.utc).isoformat())

    fails = [
        {**r, "_contract_id": contract_id}
        for r in report.get("results", [])
        if r.get("status") == "FAIL"
    ]
    if not fails:
        print("No FAIL results in the validation report — nothing to attribute.")
        return 0

    # ── Load lineage snapshot (optional) ─────────────────────────────────────
    snapshot = _load_lineage_snapshot(args.lineage) if args.lineage else {}
    if not args.lineage:
        print("No --lineage provided; skipping upstream graph traversal.")

    # ── Resolve producer repo root ────────────────────────────────────────────
    # Priority 1: registry producer_repo for this contract_id
    # Priority 2: codebase_root from lineage snapshot
    # Priority 3: cwd fallback
    repo_root = ""
    try:
        with open(args.registry, encoding="utf-8") as fh:
            reg = yaml.safe_load(fh) or {}
        for sub in reg.get("subscriptions", []):
            if sub.get("contract_id") == contract_id and sub.get("producer_repo"):
                repo_root = sub["producer_repo"]
                print(f"Producer repo (registry): {repo_root}")
                break
    except (OSError, Exception):
        pass

    if not repo_root:
        repo_root = snapshot.get("codebase_root", "")
        if repo_root:
            print(f"Producer repo (lineage snapshot): {repo_root}")

    if not repo_root or not Path(repo_root).is_dir():
        print(
            f"WARNING: producer repo '{repo_root}' not found — "
            "git blame will return synthetic entries",
            file=sys.stderr,
        )
        repo_root = str(Path.cwd())

    # ── Upstream traversal: reverse-edge BFS to identify producer nodes ─────────
    upstream = upstream_traverse(contract_id, snapshot)
    print(
        f"Upstream traversal: seed='{upstream['seed_node']}', "
        f"{len(upstream['producer_nodes'])} producer node(s), "
        f"max_hops={upstream['traversal_hops']}"
    )

    # Files extracted directly from graph (file:: nodes reachable upstream)
    upstream_files: list[str] = [
        n[len("file::"):]
        for n in upstream["producer_nodes"]
        if n.startswith("file::")
    ]

    # seed_node drives the downstream enrichment in compute_transitive_depth;
    # fall back to keyword heuristic only when upstream traversal found nothing.
    producer_node_id = upstream["seed_node"] or _find_producer_node(contract_id, snapshot)

    # ── Pre-compute records_failing overrides for drift checks ────────────────
    # A statistical_drift check is column-level: it reports records_failing=0
    # because it compares means, not individual rows.  The correct value is:
    #   1. records_failing from the range check for the same column (same field
    #      root — range and drift both fire on extracted_facts_confidence)
    #   2. If no range check exists for that field: total record count inferred
    #      from the report (highest records_failing seen across all results,
    #      which is a reliable proxy when data is violated end-to-end)
    all_results = report.get("results", [])
    max_records_in_report = max(
        (r.get("records_failing", 0) for r in all_results), default=0
    )

    def _resolve_records_failing(cr: dict) -> int | None:
        """Return override count for drift checks that report 0; else None."""
        if cr.get("check_type") != "statistical_drift":
            return None
        if cr.get("records_failing", 0) != 0:
            return None  # already correct — no override needed

        col = cr.get("column_name", "")

        # Primary: find the range check for the same column
        for other in fails:
            if (other is not cr
                    and other.get("column_name") == col
                    and other.get("check_type") == "range"):
                return other.get("records_failing", 0) or max_records_in_report

        # Secondary: any non-zero records_failing for the same column
        for other in all_results:
            if (other is not cr
                    and other.get("column_name") == col
                    and other.get("records_failing", 0) > 0):
                return other["records_failing"]

        # Fallback: total records inferred from highest count in the report
        return max_records_in_report if max_records_in_report > 0 else None

    # ── Attribute each FAIL ───────────────────────────────────────────────────
    collected: list[dict] = []
    for check_result in fails:
        column_name = check_result.get("column_name", "")
        check_type  = check_result.get("check_type", "")

        print(f"\nAttributing [{check_result.get('severity','?')}] {check_result.get('check_id','')}")

        # Step 1 — Registry blast radius
        blast = registry_blast_radius(contract_id, column_name, args.registry)
        print(f"  Registry subscribers: {[s['subscriber_id'] for s in blast]}")

        # Step 2 — Lineage transitive depth (enrichment only)
        if producer_node_id:
            lineage_depth = compute_transitive_depth(
                producer_node_id, args.lineage, max_depth=2
            )
        else:
            lineage_depth = {"direct": [], "transitive": [], "max_depth": 0}
        print(
            f"  Lineage enrichment: {len(lineage_depth['direct'])} direct, "
            f"{len(lineage_depth['transitive'])} transitive node(s)"
        )

        # Step 3 — Git blame in the PRODUCER repo
        # Primary: file paths derived from upstream graph traversal (file:: nodes).
        # Fallback: keyword heuristic search when the graph yielded no file nodes.
        producer_files = upstream_files or _find_producer_files(check_result, repo_root)
        print(
            f"  Producer files (source={'graph' if upstream_files else 'heuristic'}): "
            f"{producer_files}"
        )

        all_commits: list[dict] = []
        for file_path in producer_files:
            if not is_tracked_by_git(file_path, repo_root):
                print(f"  Skipping untracked/gitignored file: {file_path}")
                continue
            commits = get_recent_commits(file_path, repo_root, days=14)
            # Attach file_path to each commit so write_violation can include it
            for c in commits:
                c["file_path"] = file_path
            all_commits.extend(commits)

        # If no real producer files found, run against the whole repo HEAD
        if not all_commits:
            fallback = get_recent_commits(".", repo_root, days=14)
            for c in fallback:
                c["file_path"] = "."
            all_commits = fallback

        # De-duplicate by commit_hash (multiple files may share commits)
        seen_hashes: set[str] = set()
        deduped: list[dict] = []
        for c in all_commits:
            h = c.get("commit_hash", "")
            if h not in seen_hashes:
                seen_hashes.add(h)
                deduped.append(c)

        # lineage_distance: 1 for direct subscribers, 0 for producer itself
        lineage_distance = 1 if blast else 0
        blame_chain = score_candidates(deduped, run_ts, lineage_distance)
        print(f"  Blame chain candidates: {len(blame_chain)}")
        for b in blame_chain[:3]:
            print(
                f"    [{b['confidence_score']:.3f}] {b['commit_hash'][:12]} "
                f"by {b['author']} — {b['commit_message'][:60]}"
            )

        # Step 4 — Build violation log entry (file write deferred to end of run)
        entry = write_violation(
            check_result=check_result,
            registry_blast=blast,
            lineage_enrichment=lineage_depth,
            blame_chain=blame_chain,
            out_path=args.output,
            injection_note=False,   # set True if you know the data was injected
            records_failing_override=_resolve_records_failing(check_result),
        )
        collected.append(entry)

    # ── Write all entries at once ('w' mode) — one run = one clean file ───────
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for entry in collected:
            fh.write(json.dumps(entry) + "\n")

    print(f"\n{len(collected)} violation(s) attributed and written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
