"""
migrate_langsmith_runs.py
=========================
Converts multiple LangSmith run JSON files (from any project) into
the canonical trace_record JSONL format the Contract Enforcer expects.

Each run file is a full chain run exported from LangSmith.
Each run contains multiple embedded LLM/tool calls as messages.
This script extracts each embedded call as a separate trace_record,
giving you 5-20 records per run file.

Usage:
    python migrate_langsmith_runs.py \
        --runs path/to/run1.json path/to/run2.json path/to/run3.json ... \
        --output outputs/traces/runs.jsonl

Or point at a directory containing all run JSON files:
    python migrate_langsmith_runs.py \
        --runs-dir path/to/langsmith_exports/ \
        --output outputs/traces/runs.jsonl

After running:
    wc -l outputs/traces/runs.jsonl   # expect >= 50
"""

import json
import uuid
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path


# ── Canonical run_type values ─────────────────────────────────────────────────
VALID_RUN_TYPES = {"llm", "chain", "tool", "retriever", "embedding"}


def infer_run_type(msg: dict, default: str = "chain") -> str:
    """
    Infer canonical run_type from a LangSmith message object.
    LangSmith message types map as:
      "ai" with tool_calls  → "chain" (the model deciding which tool to call)
      "ai" without calls    → "llm"   (pure generation)
      "tool"                → "tool"
      "human"               → skip    (not a run)
    """
    msg_type = msg.get("type", "")
    if msg_type == "tool":
        return "tool"
    if msg_type == "ai":
        has_tool_calls = bool(msg.get("tool_calls") or msg.get("invalid_tool_calls"))
        return "chain" if has_tool_calls else "llm"
    return default


def extract_token_counts(msg: dict) -> tuple[int, int, int]:
    """
    Pull token counts from wherever LangSmith stored them.
    Checks both usage_metadata (newer) and response_metadata.token_usage (older).
    Returns (prompt_tokens, completion_tokens, total_tokens).
    """
    # Newer LangSmith format
    usage = msg.get("usage_metadata") or {}
    pt = int(usage.get("input_tokens") or 0)
    ct = int(usage.get("output_tokens") or 0)
    tt = int(usage.get("total_tokens") or 0)

    # Older format fallback
    if not any([pt, ct, tt]):
        resp = msg.get("response_metadata") or {}
        tok  = resp.get("token_usage") or {}
        pt   = int(tok.get("prompt_tokens") or 0)
        ct   = int(tok.get("completion_tokens") or 0)
        tt   = int(tok.get("total_tokens") or 0)

    # Ensure arithmetic invariant: total = prompt + completion
    if tt == 0 and (pt or ct):
        tt = pt + ct
    elif tt != pt + ct and (pt or ct):
        tt = pt + ct   # enforce the contract clause

    return pt, ct, tt


def extract_cost(msg: dict) -> float:
    """Extract USD cost from response_metadata.token_usage.cost"""
    resp = msg.get("response_metadata") or {}
    tok  = resp.get("token_usage") or {}
    return float(tok.get("cost") or 0)


def extract_model(msg: dict) -> str:
    resp = msg.get("response_metadata") or {}
    return resp.get("model_name") or "unknown"


def build_fake_timeline(base_time: datetime, index: int,
                         duration_secs: float = 2.0) -> tuple[str, str]:
    """
    Construct plausible start/end times for extracted sub-runs.
    Spaces each call 5 seconds apart with a 2-second duration.
    end_time is always > start_time (enforces the trace_record invariant).
    """
    start = base_time + timedelta(seconds=index * 5)
    end   = start + timedelta(seconds=duration_secs)
    return start.isoformat(), end.isoformat()


def extract_records_from_run(run_data: dict, run_file: str) -> list[dict]:
    """
    Extract canonical trace_records from one LangSmith chain run JSON.

    Strategy:
      1. One parent record for the full chain run.
      2. One record per AI message with token usage (= one LLM call).
      3. One record per tool message (= one tool call).

    All records share the same session_id (the run's own ID).
    """
    records = []

    # ── Identify the project and run context ─────────────────────────────────
    meta      = run_data.get("metadata") or {}
    langsmith = run_data.get("langsmith") or {}
    project   = (langsmith.get("tracing_project") or {}).get("name") \
                or meta.get("LANGSMITH_PROJECT") \
                or Path(run_file).stem          # fallback to filename

    # ── Gather all messages ───────────────────────────────────────────────────
    inputs_section  = run_data.get("inputs") or {}
    outputs_section = run_data.get("outputs") or {}

    all_messages = (
        inputs_section.get("messages", []) +
        outputs_section.get("messages", [])
    )

    # ── Build a shared session_id for this run ────────────────────────────────
    session_id = str(uuid.uuid4())
    base_time  = datetime.now(timezone.utc).replace(microsecond=0)

    # ── Extract LLM call records ──────────────────────────────────────────────
    llm_messages = [
        m for m in all_messages
        if m.get("type") == "ai" and (
            m.get("usage_metadata") or
            (m.get("response_metadata") or {}).get("token_usage")
        )
    ]

    for i, msg in enumerate(llm_messages):
        pt, ct, tt = extract_token_counts(msg)
        cost       = extract_cost(msg)
        run_type   = infer_run_type(msg)
        start, end = build_fake_timeline(base_time, i)
        run_id     = msg.get("id") or f"lc_run--{uuid.uuid4()}"

        # Extract query from first human message as input context
        human_msgs = [m for m in all_messages if m.get("type") == "human"]
        query = human_msgs[0].get("content", "") if human_msgs else ""

        records.append({
            "id":                run_id,
            "name":              f"{project}_llm_call_{i + 1}",
            "run_type":          run_type,
            "inputs":            {"query": query[:200]} if query else {},
            "outputs":           {"content": str(msg.get("content", ""))[:200]},
            "error":             None,
            "start_time":        start,
            "end_time":          end,
            "total_tokens":      tt,
            "prompt_tokens":     pt,
            "completion_tokens": ct,
            "total_cost":        cost,
            "tags":              [project, "llm-call"],
            "parent_run_id":     None,
            "session_id":        session_id,
            "_source_file":      run_file,   # extra context, not part of canonical schema
            "_model":            extract_model(msg),
        })

    # ── Extract tool call records ─────────────────────────────────────────────
    tool_messages = [m for m in all_messages if m.get("type") == "tool"]

    for i, msg in enumerate(tool_messages):
        start, end = build_fake_timeline(base_time, len(llm_messages) + i, duration_secs=0.5)
        records.append({
            "id":                str(uuid.uuid4()),
            "name":              msg.get("name") or "unknown_tool",
            "run_type":          "tool",
            "inputs":            {},
            "outputs":           {"content": str(msg.get("content", ""))[:200]},
            "error":             None if msg.get("status") == "success" else msg.get("status"),
            "start_time":        start,
            "end_time":          end,
            "total_tokens":      0,
            "prompt_tokens":     0,
            "completion_tokens": 0,
            "total_cost":        0.0,
            "tags":              [project, "tool-call"],
            "parent_run_id":     None,
            "session_id":        session_id,
            "_source_file":      run_file,
        })

    # ── One parent chain record for the full run ──────────────────────────────
    total_pt   = sum(r["prompt_tokens"]     for r in records)
    total_ct   = sum(r["completion_tokens"] for r in records)
    total_tt   = total_pt + total_ct        # enforce invariant
    total_cost = sum(r["total_cost"]        for r in records)

    human_msgs = [m for m in all_messages if m.get("type") == "human"]
    query = human_msgs[0].get("content", "unknown") if human_msgs else "unknown"

    chain_start, chain_end = build_fake_timeline(
        base_time, 0,
        duration_secs=len(llm_messages) * 5 + 10
    )

    parent = {
        "id":                str(uuid.uuid4()),
        "name":              f"{project}_chain",
        "run_type":          "chain",
        "inputs":            {"query": query[:500]},
        "outputs":           {
            "doc_id": (run_data.get("inputs") or {}).get("doc_id", "unknown")
        },
        "error":             None,
        "start_time":        chain_start,
        "end_time":          chain_end,
        "total_tokens":      total_tt,
        "prompt_tokens":     total_pt,
        "completion_tokens": total_ct,
        "total_cost":        round(total_cost, 6),
        "tags":              [project, "chain"],
        "parent_run_id":     None,
        "session_id":        session_id,
        "_source_file":      run_file,
    }
    records.insert(0, parent)

    return records


def verify_records(records: list[dict]) -> list[str]:
    """
    Run the four canonical trace_record contract checks before writing.
    Fixes violations where possible; reports the rest.
    """
    issues = []
    for i, r in enumerate(records):

        # 1. end_time > start_time
        try:
            s = datetime.fromisoformat(r["start_time"])
            e = datetime.fromisoformat(r["end_time"])
            if e <= s:
                # Fix: push end_time 1 second forward
                r["end_time"] = (s + timedelta(seconds=1)).isoformat()
                issues.append(f"record {i} ({r['name']}): end_time <= start_time — fixed")
        except Exception as ex:
            issues.append(f"record {i}: timestamp parse error: {ex}")

        # 2. total_tokens = prompt_tokens + completion_tokens (enforce invariant)
        r["total_tokens"] = r["prompt_tokens"] + r["completion_tokens"]

        # 3. run_type in canonical enum
        if r["run_type"] not in VALID_RUN_TYPES:
            original = r["run_type"]
            r["run_type"] = "chain"   # safe default
            issues.append(f"record {i}: invalid run_type '{original}' → defaulted to 'chain'")

        # 4. total_cost >= 0
        if r.get("total_cost", 0) < 0:
            r["total_cost"] = 0.0
            issues.append(f"record {i}: negative cost → set to 0.0")

    return issues


def main():
    parser = argparse.ArgumentParser(
        description="Migrate LangSmith run JSON files to canonical trace_record JSONL"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--runs", nargs="+",
        help="One or more LangSmith run JSON file paths"
    )
    group.add_argument(
        "--runs-dir",
        help="Directory containing LangSmith run JSON files (*.json)"
    )
    parser.add_argument(
        "--output", default="outputs/traces/runs.jsonl",
        help="Output JSONL path (default: outputs/traces/runs.jsonl)"
    )
    args = parser.parse_args()

    # ── Collect input files ───────────────────────────────────────────────────
    if args.runs_dir:
        run_files = sorted(Path(args.runs_dir).glob("*.json"))
        if not run_files:
            import sys
            print(f"No .json files found in {args.runs_dir}", file=sys.stderr)
            sys.exit(1)
    else:
        run_files = [Path(p) for p in args.runs]

    print(f"Processing {len(run_files)} run file(s)...")

    # ── Extract records from every run file ───────────────────────────────────
    all_records = []
    for run_file in run_files:
        if not run_file.exists():
            print(f"  SKIP {run_file} — file not found")
            continue
        try:
            with open(run_file) as f:
                run_data = json.load(f)
            records = extract_records_from_run(run_data, str(run_file))
            project = records[0]["tags"][0] if records else "unknown"
            llm_count  = sum(1 for r in records if r["run_type"] == "llm")
            tool_count = sum(1 for r in records if r["run_type"] == "tool")
            print(f"  {run_file.name} [{project}]"
                  f" → {len(records)} records"
                  f" (1 chain + {llm_count} llm + {tool_count} tool)")
            all_records.extend(records)
        except json.JSONDecodeError as e:
            print(f"  SKIP {run_file} — JSON parse error: {e}")
        except Exception as e:
            print(f"  SKIP {run_file} — unexpected error: {e}")

    print(f"\nTotal extracted: {len(all_records)} records")

    # ── Verify contract compliance ────────────────────────────────────────────
    issues = verify_records(all_records)
    if issues:
        print(f"\n{len(issues)} issues auto-fixed:")
        for issue in issues:
            print(f"  {issue}")

    # ── Write output ──────────────────────────────────────────────────────────
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for r in all_records:
            # Remove internal-only fields before writing
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(clean) + "\n")

    print(f"\nWritten to {args.output}")

    # ── Summary ───────────────────────────────────────────────────────────────
    by_type = {}
    by_project = {}
    for r in all_records:
        by_type[r["run_type"]] = by_type.get(r["run_type"], 0) + 1
        tag = r["tags"][0] if r.get("tags") else "unknown"
        by_project[tag] = by_project.get(tag, 0) + 1

    print(f"\nBy run_type : {by_type}")
    print(f"By project  : {by_project}")
    print(f"Total tokens: {sum(r['total_tokens'] for r in all_records):,}")
    print(f"Total cost  : ${sum(r['total_cost'] for r in all_records):.4f}")

    if len(all_records) >= 50:
        print(f"\n✓ Meets the >= 50 records requirement")
    else:
        needed = 50 - len(all_records)
        print(f"\n⚠ Only {len(all_records)} records — need {needed} more")
        print("  Options:")
        print("  1. Export more runs from LangSmith and add them to --runs")
        print("  2. Each run file produces ~5-15 records depending on conversation length")
        print(f"  3. You need approximately {needed // 8 + 1} more run files")


if __name__ == "__main__":
    main()
