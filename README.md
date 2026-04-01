# Data Contract Enforcer

Enforces data contracts across five weeks of pipeline outputs. Profiles JSONL data to generate [Bitol Open Data Contract Standard](https://bitol.io) v3.0.0 contracts, then validates live data snapshots against those contracts with structured per-check results.

## Project Structure

```
contracts/
  generator.py       # ContractGenerator — profiles JSONL, emits Bitol YAML + dbt schema.yml
  runner.py          # ValidationRunner  — executes all contract checks against a data snapshot

generated_contracts/
  week3-extractions.yaml       # Bitol contract for extraction records
  week3-extractions_dbt.yml    # dbt schema.yml counterpart
  week5-extractions.yaml       # Bitol contract for event stream records
  week5-extractions_dbt.yml

outputs/
  week3/extractions.jsonl      # Migrated extraction records (from extraction_ledger.jsonl)
  week5/events.jsonl           # Migrated event stream records
  migrate/migrate.py           # Migration scripts for week3 and week5 raw data

schema_snapshots/
  week3-extractions/           # Timestamped contract snapshots + baselines.json
  week5-extractions/

validation_reports/            # JSON validation reports produced by runner.py
tests/
  test_generator.py            # Unit + property tests (80 tests, Hypothesis)
```

## Quickstart

### 1. Install dependencies

```bash
uv sync
```

### 2. Generate a contract

Profiles a JSONL file and writes a Bitol YAML contract and a dbt `schema.yml`:

```bash
uv run python -m contracts.generator \
  --source outputs/week3/extractions.jsonl \
  --contract-id week3-extractions \
  --output generated_contracts/
```

Options:
- `--source`      — path to the JSONL data file
- `--contract-id` — identifier used in the contract and output filenames
- `--output`      — directory to write `{contract-id}.yaml` and `{contract-id}_dbt.yml`
- `--lineage`     — (optional) path to a lineage snapshots JSONL for downstream injection

### 3. Validate data against a contract

Runs all checks and writes a JSON report:

```bash
uv run python -m contracts.runner \
  --contract generated_contracts/week3-extractions.yaml \
  --data outputs/week3/extractions.jsonl \
  --output validation_reports/
```

Options:
- `--contract` — path to the Bitol YAML contract
- `--data`     — path to the JSONL data file to validate
- `--output`   — directory to write `{contract-id}_{timestamp}.json`; omit to print to stdout

On the first clean run (no FAILs or ERRORs) baselines are written to `schema_snapshots/{contract-id}/baselines.json` and used for statistical drift detection on subsequent runs.

### 4. Run tests

```bash
uv run pytest tests/ -q
```

## Contract Generation Logic

`generator.py` infers contract clauses directly from the data:

| Observation | Contract clause |
|---|---|
| `null_fraction == 0` | `required: true` |
| `dtype float64` | `type: number` |
| `dtype int64` | `type: integer` |
| `dtype bool` | `type: boolean` |
| column name contains `confidence` | `minimum: 0.0, maximum: 1.0` |
| `_id` suffix **and** sample values match UUID regex | `format: uuid, pattern: ^[0-9a-f-]{36}$` |
| `_at` suffix | `format: date-time` |
| string column, ≤10 distinct values | `enum: [observed values]` |
| list-valued cells | `type: array` |
| dict-valued cells (variable schema) | `type: object` |

Uniform shallow dicts (all records share identical keys, all values scalar) are inlined as `{field}_{subkey}` columns. Variable-schema dicts (e.g. `payload` in event records) are kept as `object` columns.

Ambiguous string columns are sent to an LLM for a one-sentence business description stored under `llm_annotations`. Requires `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`) in `.env`; silently skipped if unavailable.

## Validation Checks

`runner.py` executes the following checks per contract clause:

| Check | Trigger | Severity on failure |
|---|---|---|
| `required` | `required: true` | CRITICAL |
| `type` | all non-array/object columns | CRITICAL |
| `uuid_format` | `format: uuid` | CRITICAL |
| `datetime_format` | `format: date-time` | CRITICAL |
| `range` | `minimum` or `maximum` present | CRITICAL |
| `enum` | `enum` list present | HIGH |
| `statistical_drift` | numeric columns with baseline | HIGH (z>3) / WARNING (z>2) |
| `cross_field_invariants` | dataset-specific rules (see below) | CRITICAL |

### Cross-field invariants

Detected automatically from available fields:

- **Event records** — `recorded_at >= occurred_at`; `sequence_number` strictly increasing per `aggregate_id`
- **Lineage snapshots** — all edge `source`/`target` node IDs exist in `nodes[]`
- **Extraction records** — all `entity_refs` in `extracted_facts` resolve to `entities[]` of the same record
- **Trace records** — `total_tokens = prompt_tokens + completion_tokens`; `end_time > start_time`

### Report format

```json
{
  "report_id": "<uuid>",
  "contract_id": "week3-extractions",
  "snapshot_id": "<sha256 of input JSONL>",
  "run_timestamp": "2026-04-02T...",
  "total_checks": 38,
  "passed": 38,
  "failed": 0,
  "warned": 0,
  "errored": 0,
  "results": [
    {
      "check_id": "week3-extractions.fact_confidence.range",
      "column_name": "fact_confidence",
      "check_type": "range",
      "status": "PASS",
      "severity": "CRITICAL",
      "actual_value": "min=0.0, max=1.0, mean=0.72",
      "expected": "min>=0.0, max<=1.0",
      "records_failing": 0,
      "sample_failing": [],
      "message": "..."
    }
  ]
}
```

## Environment Variables

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openrouter` or `openai` (default: `openai`) |
| `OPENROUTER_API_KEY` | API key for OpenRouter |
| `OPENROUTER_MODEL` | Model to use via OpenRouter (default: `openai/gpt-4o-mini`) |
| `OPENAI_API_KEY` | API key for OpenAI direct |
| `OPENAI_MODEL` | Model for OpenAI direct (default: `gpt-4o-mini`) |

Copy `.env.example` to `.env` and fill in the relevant key. LLM annotation is best-effort — all other generator functionality works without it.
