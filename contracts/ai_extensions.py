"""
AI Contract Extensions — Extensions 1, 2, and 3.

CLI:
  python contracts/ai_extensions.py \
    --extractions outputs/week3/extractions.jsonl \
    --verdicts    outputs/week2/verdicts.jsonl \
    --output      validation_reports/ai_extensions.json \
    [--mock-embeddings]
"""

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import jsonschema
import numpy as np

WEEK3_PROMPT_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["doc_id", "source_path", "content_preview"],
    "properties": {
        "doc_id":          {"type": "string", "minLength": 36, "maxLength": 36},
        "source_path":     {"type": "string", "minLength": 1},
        "content_preview": {"type": "string", "maxLength": 8000},
    },
    "additionalProperties": False,
}

VALID_VERDICTS = {"PASS", "FAIL", "WARN"}
BASELINES_PATH = Path("schema_snapshots/baselines.json")


# ---------------------------------------------------------------------------
# Extension 1 — Embedding Drift Detection
# ---------------------------------------------------------------------------

EMBEDDING_BASELINE_PATH = Path("schema_snapshots/embedding_baselines.npz")
EMBEDDING_BASELINE_PATH_MOCK = Path("schema_snapshots/embedding_baselines_mock.npz")
EMBEDDING_DRIFT_THRESHOLD = 0.15


def _load_env() -> dict:
    """Load key=value pairs from .env in the repo root."""
    env = {}
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def embed_sample(texts: list, n: int = 200, model: str = "text-embedding-3-small",
                 mock: bool = False) -> np.ndarray:
    sample = texts[:n]
    if mock:
        content_hash = hash(tuple(sample[:10]))
        np.random.seed(abs(content_hash) % (2**31))
        return np.random.randn(len(sample), 1536).astype(np.float32)

    import os
    from openai import OpenAI

    env = _load_env()
    api_key = env.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if api_key:
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        # OpenRouter requires the provider prefix for OpenAI models
        or_model = f"openai/{model}" if "/" not in model else model
        response = client.embeddings.create(input=sample, model=or_model)
    else:
        client = OpenAI()
        response = client.embeddings.create(input=sample, model=model)

    vectors = [item.embedding for item in response.data]
    return np.array(vectors, dtype=np.float32)


def check_embedding_drift(texts: list,
                          baseline_path: Path = None,
                          threshold: float = EMBEDDING_DRIFT_THRESHOLD,
                          mock: bool = False) -> dict:
    if len(texts) < 10:
        return {
            "status": "SKIP",
            "message": "Insufficient texts for drift check (minimum 10)",
        }

    if baseline_path is None:
        baseline_path = EMBEDDING_BASELINE_PATH_MOCK if mock else EMBEDDING_BASELINE_PATH

    embeddings = embed_sample(texts, mock=mock)
    centroid = embeddings.mean(axis=0)

    baseline_path = Path(baseline_path)
    if not baseline_path.exists():
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(baseline_path, centroid=centroid)
        return {
            "status": "BASELINE_SET",
            "drift_score": 0.0,
            "message": f"Baseline established from {len(embeddings)} texts. Run again to detect drift.",
        }

    data = np.load(baseline_path)
    baseline_centroid = data["centroid"]

    cosine_similarity = (
        np.dot(centroid, baseline_centroid)
        / (np.linalg.norm(centroid) * np.linalg.norm(baseline_centroid) + 1e-9)
    )
    drift_score = abs(float(1.0 - cosine_similarity))

    return {
        "status": "FAIL" if drift_score > threshold else "PASS",
        "drift_score": round(drift_score, 4),
        "threshold": threshold,
        "interpretation": "semantic content shifted" if drift_score > threshold else "stable",
    }


def load_extraction_texts(extractions_path: str) -> list:
    texts = []
    with open(extractions_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for fact in record.get("extracted_facts", []):
                text = fact.get("text", "")
                if text:
                    texts.append(text)
    return texts


# ---------------------------------------------------------------------------
# Extension 2 — Prompt Input Schema Validation
# ---------------------------------------------------------------------------

def _prompt_input_record(record: dict) -> dict:
    """Extract only the fields the prompt schema cares about."""
    return {k: record[k] for k in ("doc_id", "source_path", "content_preview") if k in record}


def validate_prompt_inputs(extractions_path: str) -> dict:
    quarantine_path = Path("outputs/quarantine/quarantine.jsonl")
    quarantine_path.parent.mkdir(parents=True, exist_ok=True)

    validator = jsonschema.Draft7Validator(WEEK3_PROMPT_SCHEMA)

    valid_count = 0
    quarantined_count = 0

    with open(extractions_path) as fh, open(quarantine_path, "a") as qfh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            candidate = _prompt_input_record(record)

            errors = list(validator.iter_errors(candidate))
            if not errors:
                valid_count += 1
            else:
                quarantined_count += 1
                # Take the first (most relevant) error
                err = errors[0]
                quarantine_entry = {
                    "record": record,
                    "validation_error": err.message,
                    "error_path": list(err.absolute_path),
                    "quarantined_at": datetime.now(timezone.utc).isoformat(),
                }
                qfh.write(json.dumps(quarantine_entry) + "\n")

    return {
        "valid": valid_count,
        "quarantined": quarantined_count,
        "quarantine_path": str(quarantine_path),
    }


# ---------------------------------------------------------------------------
# Extension 3 — LLM Output Schema Violation Rate
# ---------------------------------------------------------------------------

VIOLATION_LOG_PATH = Path("violation_log/violations.jsonl")


def check_output_violation_rate(
    verdicts_path: str,
    violation_log_path: Path = VIOLATION_LOG_PATH,
) -> dict:
    total = 0
    violations = 0

    with open(verdicts_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total += 1
            if record.get("overall_verdict") not in VALID_VERDICTS:
                violations += 1

    violation_rate = violations / total if total > 0 else 0.0

    # Load baseline rate
    baseline_rate = None
    if BASELINES_PATH.exists():
        with open(BASELINES_PATH) as f:
            baselines = json.load(f)
        baseline_rate = baselines.get("output_violation_rate")

    # Trend
    if baseline_rate is None:
        trend = "stable"
    elif violation_rate > baseline_rate * 1.5:
        trend = "rising"
    elif violation_rate < baseline_rate * 0.5:
        trend = "falling"
    else:
        trend = "stable"

    status = "WARN" if (trend == "rising" or violation_rate > 0.02) else "PASS"

    if status == "WARN":
        violation_log_path = Path(violation_log_path)
        violation_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "violation_id": str(uuid.uuid4()),
            "check_id": "ai_extensions.output_violation_rate",
            "detected_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "blast_radius": {
                "source": "registry",
                "direct_subscribers": [],
                "transitive_nodes": [],
                "contamination_depth": 0,
                "note": "output_violation_rate threshold breached on week2 verdict records",
            },
            "blame_chain": [],
            "records_failing": violations,
            "violation_rate": round(violation_rate, 6),
            "trend": trend,
            "severity": "WARNING",
        }
        with violation_log_path.open("a") as vfh:
            vfh.write(json.dumps(entry) + "\n")

    return {
        "total_records": total,
        "violations": violations,
        "violation_rate": round(violation_rate, 6),
        "baseline_rate": baseline_rate,
        "trend": trend,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="AI Contract Extensions (Extensions 1, 2 & 3)")
    parser.add_argument("--extractions", required=True, help="Week 3 extractions JSONL")
    parser.add_argument("--verdicts", required=True, help="Week 2 verdicts JSONL")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--mock-embeddings", action="store_true",
                        help="Use mock embeddings (no OpenAI API call)")
    args = parser.parse_args()

    print("Extension 1: checking embedding drift...")
    texts = load_extraction_texts(args.extractions)
    drift_result = check_embedding_drift(texts, mock=args.mock_embeddings)
    print(f"  status={drift_result['status']}  texts_collected={len(texts)}")

    print("Extension 2: validating prompt inputs...")
    prompt_result = validate_prompt_inputs(args.extractions)
    print(f"  valid={prompt_result['valid']}  quarantined={prompt_result['quarantined']}")

    print("Extension 3: checking output violation rate...")
    violation_result = check_output_violation_rate(args.verdicts)
    print(f"  rate={violation_result['violation_rate']}  status={violation_result['status']}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_drift": drift_result,
        "prompt_input_validation": prompt_result,
        "output_violation_rate": violation_result,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
