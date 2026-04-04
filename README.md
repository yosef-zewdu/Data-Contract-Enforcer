# Data Contract Enforcer — Week 7

Schema integrity and lineage attribution system for a five-week AI pipeline. Profiles JSONL outputs to generate [Bitol Open Data Contract Standard](https://bitol.io) v3.0.0 contracts, validates live snapshots against those contracts, traces violations to their source commit, detects schema evolution, applies AI-specific checks, and produces a plain-language enforcer report.

---

## Repository Layout

```
contracts/
  generator.py         # ContractGenerator  — profiles JSONL, emits Bitol YAML + dbt schema.yml
  runner.py            # ValidationRunner   — executes all contract checks against a data snapshot
  attributor.py        # ViolationAttributor — registry-first blast radius + git blame chain
  schema_analyzer.py   # SchemaEvolutionAnalyzer — diffs two snapshots, classifies breaking changes
  ai_extensions.py     # AI Contract Extensions — embedding drift, prompt schema, output violation rate
  report_generator.py  # EnforcerReport — aggregates all outputs into report_data.json

scripts/
  create_violation.py  # Injects canonical confidence scale violation (0.0–1.0 → 0–100) for testing

contract_registry/
  subscriptions.yaml   # Subscriber registry — blast radius source of truth

generated_contracts/   # OUTPUT: Bitol YAML + dbt schema.yml per contract
  week1-intent-records.yaml
  week2-verdict-records.yaml
  week3-document-refinery-extractions.yaml
  week4-lineage-snapshots.yaml
  week5-event-records.yaml
  langsmith-traces.yaml
  *_dbt.yml            # dbt counterparts for each contract

outputs/               # INPUT: prior-week pipeline outputs
  week1/intent_records.jsonl
  week2/verdicts.jsonl
  week3/extractions.jsonl
  week3/extractions_violated.jsonl   # created by scripts/create_violation.py
  week4/lineage_snapshots.jsonl
  week5/events.jsonl
  traces/runs.jsonl

schema_snapshots/      # OUTPUT: timestamped snapshots per contract + statistical baselines
  {contract-id}/
    YYYYMMDD_HHMMSS.yaml
  baselines.json
  embedding_baselines.npz

validation_reports/    # OUTPUT: JSON validation reports from runner.py
  clean_run.json
  violated_with_drift.json
  schema_evolution_week3.json
  ai_extensions.json

violation_log/
  violations.jsonl     # OUTPUT: attributed violation records from attributor.py

enforcer_report/
  report_data.json     # OUTPUT: machine-generated summary report
```

---

## Reproducing the Full Pipeline (fresh clone)

### 0. Install dependencies

```bash
uv sync
```

Optional: copy `.env.example` to `.env` and add `OPENROUTER_API_KEY` or `OPENAI_API_KEY` for LLM annotation and real embedding drift. All steps work without it via `--mock-embeddings`.

---

### Phase 1 — Generate contracts

Run once per data source. Each run writes a timestamped snapshot to `schema_snapshots/{contract-id}/`.

```bash
python contracts/generator.py \
  --source outputs/week3/extractions.jsonl \
  --contract-id week3-document-refinery-extractions \
  --lineage outputs/week4/lineage_snapshots.jsonl \
  --registry contract_registry/subscriptions.yaml \
  --output generated_contracts/
```

Repeat for other contracts:

```bash
python contracts/generator.py --source outputs/week1/intent_records.jsonl \
  --contract-id week1-intent-records --output generated_contracts/

python contracts/generator.py --source outputs/week2/verdicts.jsonl \
  --contract-id week2-verdict-records --output generated_contracts/

python contracts/generator.py --source outputs/week4/lineage_snapshots.jsonl \
  --contract-id week4-lineage-snapshots --output generated_contracts/

python contracts/generator.py --source outputs/week5/events.jsonl \
  --contract-id week5-event-records --output generated_contracts/

python contracts/generator.py --source outputs/traces/runs.jsonl \
  --contract-id langsmith-traces --output generated_contracts/
```

---

### Phase 2A — Establish statistical baselines (clean run)

Baselines must be written from clean data before running on violated data.

```bash
python contracts/runner.py \
  --contract generated_contracts/week3-document-refinery-extractions.yaml \
  --data outputs/week3/extractions.jsonl \
  --mode AUDIT \
  --output validation_reports/clean_run.json
```

---

### Phase 2B — Inject a violation

Multiplies every `extracted_facts[*].confidence` by 100 (0.0–1.0 → 0–100 scale change):

```bash
python scripts/create_violation.py
```

Output: `outputs/week3/extractions_violated.jsonl`

---

### Phase 2C — Validate violated data

Both the range check and the statistical drift check must fire:

```bash
python contracts/runner.py \
  --contract generated_contracts/week3-document-refinery-extractions.yaml \
  --data outputs/week3/extractions_violated.jsonl \
  --mode AUDIT \
  --output validation_reports/violated_with_drift.json
```

Expected result: `range` FAIL + `statistical_drift` FAIL, `extraction_model` PASS (0 false alarms).

---

### Phase 3 — Attribute violations

Traces each violation to a git commit via blame chain; writes blast radius from the registry:

```bash
python contracts/attributor.py \
  --violation validation_reports/violated_with_drift.json \
  --lineage outputs/week4/lineage_snapshots.jsonl \
  --registry contract_registry/subscriptions.yaml \
  --output violation_log/violations.jsonl
```

---

### Phase 4 — Detect schema evolution

First produce a second snapshot from the evolved data without overwriting the canonical contract:

```bash
python contracts/generator.py \
  --source outputs/week3/extractions_violated.jsonl \
  --contract-id week3-document-refinery-extractions \
  --lineage outputs/week4/lineage_snapshots.jsonl \
  --registry contract_registry/subscriptions.yaml \
  --output generated_contracts/ \
  --snapshot-only
```

`--snapshot-only` writes only the timestamped snapshot to `schema_snapshots/`. The primary contract in `generated_contracts/` is **not** overwritten.

Then diff the two snapshots:

```bash
python contracts/schema_analyzer.py \
  --contract-id week3-document-refinery-extractions \
  --since "7 days ago" \
  --output validation_reports/schema_evolution_week3.json
```

Exits with code 1 if breaking changes are detected.

---

### Phase 5 — AI contract extensions

Three checks: embedding drift, prompt input schema validation, LLM output violation rate.

```bash
# With real embeddings (requires API key in .env):
python contracts/ai_extensions.py \
  --extractions outputs/week3/extractions.jsonl \
  --verdicts outputs/week2/verdicts.jsonl \
  --output validation_reports/ai_extensions.json

# Without API key:
python contracts/ai_extensions.py \
  --extractions outputs/week3/extractions.jsonl \
  --verdicts outputs/week2/verdicts.jsonl \
  --output validation_reports/ai_extensions.json \
  --mock-embeddings
```

Non-conforming prompt records are quarantined to `outputs/quarantine/quarantine.jsonl`.
A WARN entry is appended to `violation_log/violations.jsonl` when the output violation rate exceeds 2%.

---

### Phase 6 — Generate enforcer report

Aggregates all validation outputs into a single scored report:

```bash
python contracts/report_generator.py \
  --reports-dir validation_reports/ \
  --violations violation_log/violations.jsonl \
  --registry contract_registry/subscriptions.yaml \
  --output enforcer_report/report_data.json
```

---

## Contract Generation Logic

`generator.py` infers contract clauses directly from the data:

| Observation | Contract clause |
|---|---|
| `null_fraction == 0` | `required: true` |
| `dtype float64` | `type: number` |
| `dtype int64` | `type: integer` |
| column name contains `confidence` | `minimum: 0.0, maximum: 1.0` |
| `_id` suffix + UUID sample values | `format: uuid` |
| `_at` suffix | `format: date-time` |
| string column, ≤10 distinct values | `enum: [observed values]` |
| uniform shallow dicts | inlined as `{field}_{subkey}` columns |

LLM annotation (ambiguous columns get a one-sentence business description) requires an API key; silently skipped if unavailable.

---

## Validation Checks

| Check | Trigger | Severity on failure |
|---|---|---|
| `required` | `required: true` | CRITICAL |
| `type` | all scalar columns | CRITICAL |
| `uuid_format` | `format: uuid` | CRITICAL |
| `datetime_format` | `format: date-time` | CRITICAL |
| `range` | `minimum` / `maximum` present | CRITICAL |
| `enum` | `enum` list present | HIGH |
| `pattern` | `pattern` present | HIGH |
| `statistical_drift` | numeric columns with baseline | HIGH (z>3) / WARNING (z>2) |
| `cross_field_invariants` | dataset-specific rules | CRITICAL |

Cross-field invariants checked automatically:
- **Extractions** — `entity_refs` in each fact resolve to `entities[]` of the same record
- **Events** — `recorded_at >= occurred_at`; `sequence_number` monotonically increasing per `aggregate_id`
- **Lineage** — every edge `source`/`target` references a node in `nodes[]`
- **Traces** — `total_tokens = prompt_tokens + completion_tokens`; `end_time > start_time`

---

## Schema Evolution Classification

| Change | Compatible? | Severity |
|---|---|---|
| Add optional field | Yes | COMPATIBLE |
| Add required field | No | BREAKING |
| Remove field | No | BREAKING |
| Rename field | No | BREAKING |
| Narrow type (float→int) | No | BREAKING |
| Widen type (int→bigint) | Yes | COMPATIBLE |
| Remove enum value | No | BREAKING |
| Add enum value | Yes | COMPATIBLE |
| Unit range → non-unit range (0.0–1.0 → 0–100) | No | **CRITICAL** |

---

## Health Score Formula

A single 0–100 score for the monitored data system, with a one-sentence narrative.

```
score = (checks_passed / total_checks) × 100 − (20 × CRITICAL_violations)
score = clamp(score, 0, 100)
```

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | API key for OpenRouter (embeddings + LLM annotation) |
| `OPENAI_API_KEY` | API key for OpenAI direct |
| `OPENROUTER_MODEL` | Model via OpenRouter (default: `openai/gpt-4o-mini`) |
| `OPENAI_MODEL` | Model via OpenAI direct (default: `gpt-4o-mini`) |
