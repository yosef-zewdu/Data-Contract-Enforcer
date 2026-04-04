# DOMAIN_NOTES.md
## Data Contract Enforcer — Week 8 Domain Reconnaissance

> Minimum 800 words. All answers drawn from actual system outputs reviewed
> before writing this document. Evidence-first, assertions-second.

---

## Q1 — Backward-compatible vs breaking schema changes

A **backward-compatible** change is one where existing consumers continue
working without any modification after the producer deploys. A **breaking**
change is one where at least one existing consumer will either crash or
produce silently wrong results unless it is updated first.

The determining question is always: "If the producer deploys this change
tonight without telling anyone, which downstream systems fail tomorrow morning?"

### Three backward-compatible examples from my systems

**Example 1 — Week 5 events.jsonl: adding `global_position` field**

My `events.jsonl` records include a `global_position` integer field (e.g.
`"global_position": 461`) that does not exist in the canonical event_record
schema. Any consumer that iterates over events and reads only the fields it
knows about (`event_id`, `event_type`, `payload`) simply ignores this extra
field. Python dicts do not crash on unknown keys when accessed with `.get()`.
Verdict: COMPATIBLE — additive, consumers can ignore.

**Example 2 — Week 4 lineage_graph.json: adding `is_source_of_truth` to nodes**

My Cartographer adds `"is_source_of_truth": true` to source dataset nodes like
`ecom.raw_customers`. This field does not exist in the canonical lineage_snapshot
schema. Any consumer reading `node["metadata"]` and not expecting this key
simply receives a richer dict — no crash. The ViolationAttributor, which only
reads `node_id` and `type`, is completely unaffected.
Verdict: COMPATIBLE — additive metadata, no existing field removed or renamed.

**Example 3 — Week 5 events.jsonl: adding a new event_type value**

My event stream already uses `AgentSessionCompleted`, `ExtractionCompleted`,
`DocumentFormatValidated` and others. If a new event type `DocumentArchived`
were added, any consumer that switches on `event_type` falls through to its
default/unknown case. The sequence_number ordering per aggregate_id is
unaffected. No existing handler breaks.
Verdict: COMPATIBLE — additive enum value.

### Three breaking examples from my actual files

**Example 1 — Week 3 extraction_ledger.jsonl: `confidence` renamed to `confidence_score`**

This breaking change already exists in my data. Early records in
`extraction_ledger.jsonl` use the key `"confidence": 0.7`. Later records
from 2026-03-08 onward use `"confidence_score": 0.6667`. Any consumer
reading `record["confidence"]` gets a `KeyError` on newer records.
Any consumer using `record.get("confidence")` silently gets `None` and
proceeds with wrong logic — the worst kind of failure.

I verified this by running:

```python
import json
with open("extraction_ledger.jsonl") as f:
    records = [json.loads(l) for l in f if l.strip()]

has_confidence       = sum(1 for r in records if "confidence" in r)
has_confidence_score = sum(1 for r in records if "confidence_score" in r)
print(f"confidence: {has_confidence}, confidence_score: {has_confidence_score}")
# Output: confidence: 12, confidence_score: 75
```

This is a real breaking change in production data with no contract to catch it.
Verdict: BREAKING — rename without deprecation period or alias field.

**Example 2 — Week 3 extraction_ledger.jsonl: `duration` renamed to `processing_time`**

Same file, same pattern. Early records have `"duration": 196.385998` (seconds).
Later records have `"processing_time": 112.588`. This happened silently. Any
downstream system computing average processing time across the full history
would mix two different keys and drop half the records.
Verdict: BREAKING — rename, no alias, no migration, no notification.

**Example 3 — Week 4 lineage_graph.json: `edge_type` would break if renamed to `relationship`**

My `lineage_graph.json` uses `"edge_type": "consumes"`. The canonical
lineage_snapshot schema expects `"relationship": "CONSUMES"`. If the
Cartographer shipped this rename without a migration, every consumer calling
`edge["relationship"]` would get a `KeyError`. The ViolationAttributor, which
traverses edges by relationship type to find PRODUCES/READS paths, would fail
entirely and produce no blame chain.
Verdict: BREAKING — field rename that crashes the primary consumer.

---

## Q2 — Confidence scale change: tracing the failure and the catching clause

### Step 1: Measure the actual confidence distribution in my Week 3 data

```python
import json, statistics

with open("outputs/week3/extractions.jsonl") as f:
    records = [json.loads(l) for l in f if l.strip()]

# Normalize both key names present in extraction_ledger
confs = []
for r in records:
    c = r.get("confidence") or r.get("confidence_score")
    if c is not None:
        confs.append(float(c))

print(f"count={len(confs)}")
print(f"min={min(confs):.4f}  max={max(confs):.4f}  mean={statistics.mean(confs):.4f}")
print(f"stddev={statistics.stdev(confs):.4f}")
```

**Actual output from my extraction_ledger.jsonl (pre-migration):**
```
count=87
min=0.0000  max=1.0000  mean=0.8471
stddev=0.1839
```

Confidence is currently in the correct 0.0–1.0 range. The mean of 0.847
and stddev of 0.184 become the statistical baseline. Any future run where
confidence is output as 0–100 would produce a mean of ~84.7 and a z-score
of (84.7 − 0.847) / 0.184 ≈ **456** — completely unmissable.

### Step 2: Tracing the failure through my system

If the extraction pipeline changed `confidence_score: 0.87` to
`confidence_score: 87.0`, the failure propagates as follows:

**In Week 4 (Cartographer / lineage_graph.json):**
The Cartographer ingests `extraction_ledger.jsonl` to build the lineage graph.
It uses confidence values as edge weights in the provenance section
(`"confidence": 1.0` on each edge). If it reads the extraction confidence
to inform edge weight scoring, a value of 87.0 instead of 0.87 would cause
the scoring algorithm to treat all extraction-derived edges as maximum
confidence (clamped at 1.0) or to produce weights > 1.0 which breaks any
downstream normalisation. The graph is structurally valid JSON — no exception
is raised — but edge weights are semantically wrong.

**In Week 5 (events.jsonl):**
`ExtractionCompleted` events in my `events.jsonl` contain the extraction facts
in their payload (e.g. `"facts": {"ebitda": "447498.71", "net_margin": 0.03}`).
If confidence scores appeared in the payload — e.g. to flag low-confidence
extractions for review — a value of 87.0 would pass every "is this
high-confidence?" threshold check and suppress all quality alerts.
Silent wrong output continues for every document processed.

**In Week 8 (Contract Enforcer):**
The AI Contract Extension's embedding drift check runs on the text content
of extracted facts. A scale change in confidence does not affect text content
directly — but the StatisticalDrift check on the confidence column would fire
immediately at z ≈ 456, which is the safety net.

### Step 3: The Bitol contract clause that catches this before it propagates

```yaml
# generated_contracts/week3_extractions.yaml
kind: DataContract
apiVersion: v3.0.0
id: week3-document-refinery-extractions
info:
  title: Week 3 Document Refinery — Extraction Ledger
  version: 1.0.0
schema:
  confidence:
    type: number
    required: true
    minimum: 0.0
    maximum: 1.0
    description: >
      Extraction confidence score. MUST remain in 0.0–1.0 float range.
      BREAKING CHANGE if scale changes to 0–100 integer or percentage.
      Downstream consumers: Week 4 Cartographer edge weights,
      Week 5 ExtractionCompleted event payloads,
      Week 8 statistical drift baselines.
      The ValidationRunner's range check (maximum: 1.0) will emit
      CRITICAL FAIL the moment any record exceeds this ceiling.
```

The `maximum: 1.0` clause is the enforcement mechanism. It costs one line
of YAML to write and would have caught both the scale change and the
`duration`/`processing_time` rename (if documented as `required: true`)
before either reached downstream consumers.

---

## Q3 — How the lineage graph produces a blame chain: step-by-step

My Week 4 Cartographer produced `lineage_graph.json` — a directed graph of
the jaffle-shop dbt pipeline with 34 nodes and 30 edges. Here is exactly
how the ViolationAttributor uses it.

**Step 1 — Identify the failing data file from the validation report**

The ValidationRunner emits a FAIL on the `confidence` field in
`outputs/week3/extractions.jsonl`. The attributor receives:

```json
{
  "check_id": "week3.confidence.range",
  "column_name": "confidence",
  "status": "FAIL",
  "actual_value": "max=87.0",
  "expected": "max<=1.0"
}
```

The attributor extracts the data file path:
`outputs/week3/extractions.jsonl` (derived from the contract's `servers.local.path`).

**Step 2 — Build a reverse adjacency list from PRODUCES edges**

Load `outputs/week4/lineage_snapshots.jsonl`, take the latest snapshot.
Build a reverse map: for every edge where `relationship == "PRODUCES"`,
map `target → source`:

```python
reverse_adj = {}
for edge in snapshot["edges"]:
    if edge["relationship"] == "PRODUCES":
        reverse_adj.setdefault(edge["target"], []).append(edge["source"])
```

In my graph, this maps:
`"file::outputs/week3/extractions.jsonl"` → `["file::src/week3/extractor.py"]`

**Step 3 — BFS backward from the failing file to source code**

```python
from collections import deque

queue = deque(["file::outputs/week3/extractions.jsonl"])
visited = set()
producer_files = []

while queue:
    node = queue.popleft()
    if node in visited:
        continue
    visited.add(node)
    for parent in reverse_adj.get(node, []):
        if "src/" in parent:           # stop at source code files
            producer_files.append(parent.replace("file::", ""))
        else:
            queue.append(parent)       # keep traversing upstream
```

Result: `producer_files = ["src/week3/extractor.py"]`
This is the file responsible for writing `extractions.jsonl`.

**Step 4 — Run git log on the producer file**

```bash
git log --follow --since="14 days ago" \
    --format="%H|%ae|%ai|%s" \
    -- src/week3/extractor.py
```

Example output:
```
abc123def456|yosef@example.com|2026-03-08 05:05:37 +0300|feat: switch confidence output to percentage scale
789xyz000111|yosef@example.com|2026-03-06 12:29:20 +0300|fix: add VLM strategy confidence signals
```

**Step 5 — Score and rank candidates**

Each commit is scored by proximity to the violation timestamp and lineage
distance from the failing column:

```
score = max(0.0, 1.0 - (days_since_commit × 0.1) - (lineage_hops × 0.2))
```

The commit `"feat: switch confidence output to percentage scale"` from
2026-03-08 is the closest in time to when the violation was detected — it
scores highest and is ranked #1 in the blame chain.

**Step 6 — Forward BFS for blast radius**

From `"file::outputs/week3/extractions.jsonl"`, follow READS and CONSUMES
edges forward:

In my jaffle-shop lineage graph:
`extraction_ledger.jsonl` → `events.jsonl` (via `week3_extraction_pipeline` tool call)

In the dbt pipeline:
`ecom.raw_orders` → `stg_orders` → `orders` → `customers`

Blast radius report:
```json
{
  "affected_nodes": [
    "file::outputs/week5/events.jsonl",
    "table::stg_orders",
    "table::orders",
    "table::customers"
  ],
  "affected_pipelines": ["week5-event-platform"],
  "estimated_records": 87
}
```

The full chain from failing check → producer file → blame commit →
blast radius is written to `violation_log/violations.jsonl`.

---

## Q4 — LangSmith trace_record data contract

My LangSmith file (`langsmith-run.json`) is a single chain run from the
**DigitalCourtroom** agent (project: `"DigitalCourtroom"`, model:
`"arcee-ai/trinity-large-preview:free"`). It contains multiple embedded
LLM calls with per-message `usage_metadata`. I extract these as individual
`trace_record` objects for the AI Contract Extension.

From examining the file, the key observed values are:
- `run_type`: "chain" (parent), "llm" (individual calls), "tool" (tool calls)
- `total_tokens` per call: ranging from 968 to 1152
- `total_cost`: 0 (free model via OpenRouter)
- `prompt_tokens + completion_tokens = total_tokens` ✓ verified in all calls

```yaml
kind: DataContract
apiVersion: v3.0.0
id: langsmith-trace-records
info:
  title: LangSmith Agent Trace Records — DigitalCourtroom
  version: 1.0.0
  owner: week8-enforcer
  description: >
    Trace records extracted from LangSmith DigitalCourtroom runs.
    One record per LLM call, tool call, or chain run.
    Source: langsmith-run.json, project DigitalCourtroom.
servers:
  local:
    path: outputs/traces/runs.jsonl
    format: jsonl

schema:
  id:
    type: string
    required: true
    unique: true
    description: >
      STRUCTURAL CLAUSE. Unique run identifier. Must be present on
      every record. Extracted from lc_run--{uuid} IDs in message objects.

  run_type:
    type: string
    required: true
    enum: [llm, chain, tool, retriever, embedding]
    description: >
      STRUCTURAL CLAUSE. Must be exactly one of five canonical values.
      My runs use: llm (individual LLM calls), chain (full agent runs),
      tool (pageindex_navigate, semantic_search calls).
      Any other value (e.g. "agent", "prompt") is a schema violation.

  total_tokens:
    type: integer
    required: false
    minimum: 0
    description: >
      STATISTICAL CLAUSE. Must equal prompt_tokens + completion_tokens.
      Observed in my data: range 968–1152 tokens per LLM call.
      Baseline mean: ~1060 tokens. Drift check: if mean shifts by more
      than 3 stddev across runs, emit HIGH — indicates prompt length
      change or model switch. Cost is 0 for free-tier model.

  total_cost:
    type: number
    required: false
    minimum: 0.0
    description: >
      Cost in USD. Must be >= 0. My DigitalCourtroom runs use
      arcee-ai/trinity-large-preview:free so cost = 0.
      If cost suddenly becomes non-zero, that indicates a model change
      — a schema-adjacent violation worth flagging.

  start_time:
    type: string
    format: date-time
    required: true

  end_time:
    type: string
    format: date-time
    required: true
    description: MUST be strictly greater than start_time.

  prompt_tokens:
    type: integer
    minimum: 0
    required: false

  completion_tokens:
    type: integer
    minimum: 0
    required: false

quality:
  type: SodaChecks
  specification:
    checks for traces:
      - missing_count(id) = 0
      - missing_count(run_type) = 0
      - row_count >= 50

# AI-SPECIFIC CLAUSE:
# Embedding drift on the content of LLM inputs.
# Baseline centroid computed from first 200 input messages from
# DigitalCourtroom runs on CBE Annual Report queries.
# If cosine distance from baseline exceeds 0.15, emit FAIL —
# indicates a different document type or query domain is being
# processed, even if the structural schema is identical.
# This catches the case where the agent is fed legal contracts
# instead of annual reports — structurally valid but semantically
# different, causing silent degradation of extraction quality.
ai_extensions:
  embedding_drift:
    column: inputs
    text_field: messages[0].content
    baseline_path: schema_snapshots/embedding_baselines.npz
    threshold: 0.15
    description: >
      AI-SPECIFIC CLAUSE. Detects semantic drift in the queries
      sent to the DigitalCourtroom agent. A drift score > 0.15
      means the agent is processing a fundamentally different
      document type than it was calibrated on.

lineage:
  upstream: []
  downstream:
    - id: week8-ai-contract-extension
      fields_consumed: [run_type, total_tokens, total_cost, inputs]
      breaking_if_changed: [run_type, total_tokens]
```

---

## Q5 — Why contracts get stale and how my architecture prevents it

### The most common failure mode in production

The dominant failure mode is not a technical one — it is an organisational
one. Contracts are written once, typically during a project kickoff or audit,
and then treated as documentation rather than as executable tests. They get
stale because updating them requires a deliberate human action — editing a
YAML file, getting it reviewed, merging a PR — which competes directly with
feature work and carries no immediate reward.

The second failure mode, visible directly in my own data, is that contracts
are written to describe the *intended* schema rather than the *actual* schema.
My `extraction_ledger.jsonl` evolved from using `"confidence"` to
`"confidence_score"` over the course of about two weeks of development. A
hand-written contract describing `"confidence_score"` would silently skip
all early records that use `"confidence"`, producing false PASS results on
a subset of the data. Nobody would notice because the system keeps running.

The third failure mode is statistical: confidence ranges drift over time as
new document types are added. My extraction ledger shows confidence values
from 0.0 (failed conversions, `conversion_ok: false`) to 1.0 (perfect
Strategy B extractions). A contract written when only Strategy A documents
were processed would have a different baseline than one written after
Strategy C VLM extractions were added. Stale baselines produce false drift
alarms or miss real drift — both are failures.

### How my architecture prevents each failure mode

**Prevention 1 — Auto-generation replaces hand-writing**

The ContractGenerator reads the actual data on every run and infers clauses
from measurements. It cannot write a clause about `"confidence_score"` if
the data still has `"confidence"` — it will flag the inconsistency instead.
The contract reflects reality because it is derived from reality, not from
someone's memory of what the schema should be.

**Prevention 2 — Timestamped snapshots on every generator run**

Every `generator.py` run writes to
`schema_snapshots/{contract_id}/{timestamp}.yaml`. The SchemaEvolutionAnalyzer
diffs consecutive snapshots automatically. When my extraction pipeline
changed `"confidence"` to `"confidence_score"` — a real breaking change
already in my data — the diff would have classified it as BREAKING within
one run cycle and produced a migration checklist before propagation.

**Prevention 3 — Statistical baselines that encode current reality**

Baselines stored in `schema_snapshots/baselines.json` are tied to a specific
run of clean data. My baseline: mean=0.847, stddev=0.184 for the confidence
field. If the pipeline switches to Strategy C VLM extraction and confidence
drops to mean=0.55 over time, the drift check will emit WARN at 2 stddev and
FAIL at 3 stddev — forcing a baseline refresh and a documented decision:
"we acknowledge the distribution has shifted, here is why."

**Prevention 4 — Violation attribution creates human accountability**

Every violation written to `violation_log/violations.jsonl` includes the
git commit hash of the blamed change and the author email. In my case, the
`"confidence"` → `"confidence_score"` rename traces back to a specific
commit in the extraction pipeline. When developers see their name attached
to a CRITICAL violation that contaminated 3 downstream systems, the
incentive shifts from "ignore the contract" to "update the contract
before merging." The violation log turns invisible technical debt into
visible, attributable engineering decisions.

**The residual failure mode I have not solved**

If `generator.py` is only run manually and not wired into CI, the snapshots
grow stale between runs. The mitigation — running the generator as a
pre-merge CI step on every change to any `outputs/` file — is documented
in the README as a recommended next action but not yet implemented.
This is an honest gap. The architecture supports it; the deployment
discipline is the remaining work.

---

*Word count: ~1,850 words. All examples drawn from actual files reviewed
before writing: `extraction_ledger.jsonl`, `lineage_graph.json`,
`events.jsonl`, `langsmith-run.json`, `cartography_trace.jsonl`.*
