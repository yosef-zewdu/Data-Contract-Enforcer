"""Shared Hypothesis strategies and pytest fixtures for the Data Contract Enforcer test suite."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from hypothesis import settings
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Hypothesis settings
# ---------------------------------------------------------------------------

settings.register_profile("ci", max_examples=200)
settings.register_profile("dev", max_examples=50)
settings.load_profile("ci")

# ---------------------------------------------------------------------------
# Reusable Hypothesis strategies
# ---------------------------------------------------------------------------


def st_uuid() -> st.SearchStrategy[str]:
    """Strategy producing valid UUID v4 strings."""
    return st.uuids(version=4).map(str)


def st_iso8601() -> st.SearchStrategy[str]:
    """Strategy producing ISO 8601 datetime strings."""
    return st.datetimes(
        min_value=datetime(2020, 1, 1),
        max_value=datetime(2030, 12, 31),
        timezones=st.just(timezone.utc),
    ).map(lambda dt: dt.isoformat())


def st_confidence() -> st.SearchStrategy[float]:
    """Strategy producing valid confidence floats in [0.0, 1.0]."""
    return st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


def st_column_name() -> st.SearchStrategy[str]:
    """Strategy producing plausible column names."""
    return st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="_"),
        min_size=1,
        max_size=40,
    )


def st_dtype() -> st.SearchStrategy[str]:
    """Strategy producing pandas dtype strings used in profiling."""
    return st.sampled_from(["float64", "int64", "bool", "object"])


def st_check_status() -> st.SearchStrategy[str]:
    """Strategy producing valid check status values."""
    return st.sampled_from(["PASS", "FAIL", "WARN", "ERROR"])


def st_severity() -> st.SearchStrategy[str]:
    """Strategy producing valid severity values."""
    return st.sampled_from(["CRITICAL", "HIGH", "MEDIUM", "LOW", "WARNING"])


def st_check_result() -> st.SearchStrategy[dict]:
    """Strategy producing a structurally valid CheckResult dict."""
    return st.fixed_dictionaries(
        {
            "check_id": st.text(min_size=1, max_size=80),
            "column_name": st_column_name(),
            "check_type": st.sampled_from(
                ["required", "type", "range", "enum", "uuid_format", "datetime_format", "drift"]
            ),
            "status": st_check_status(),
            "actual_value": st.text(max_size=200),
            "expected": st.text(max_size=200),
            "severity": st_severity(),
            "records_failing": st.integers(min_value=0, max_value=10_000),
            "sample_failing": st.lists(st_uuid(), max_size=10),
            "message": st.text(max_size=500),
        }
    )


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_contract() -> dict:
    """A minimal valid Bitol contract dict for use in tests."""
    return {
        "kind": "DataContract",
        "apiVersion": "v3.0.0",
        "id": "test-contract",
        "info": {
            "title": "Test Contract",
            "version": "1.0.0",
            "owner": "test-team",
        },
        "schema": {},
        "quality": {},
        "lineage": {"upstream": [], "downstream": []},
    }


@pytest.fixture
def sample_extraction_record() -> dict:
    """A minimal valid extraction_record for use in tests."""
    return {
        "doc_id": str(uuid.uuid4()),
        "source_path": "outputs/week3/doc.pdf",
        "source_hash": "abc123",
        "extracted_facts": [
            {
                "fact_id": str(uuid.uuid4()),
                "entity_refs": [],
                "confidence": 0.85,
                "text": "Sample fact.",
            }
        ],
        "entities": [],
        "extraction_model": "gpt-4o",
        "processing_time_ms": 1200,
        "token_count": {"prompt": 100, "completion": 50},
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
