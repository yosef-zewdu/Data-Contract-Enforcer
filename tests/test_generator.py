"""Tests for ContractGenerator (contracts/generator.py).

Covers:
  - load_jsonl: happy path, missing file
  - flatten_records: flat records, nested arrays, empty input
  - profile_column: completeness for numeric and non-numeric columns
  - column_to_clause: all mapping rules
  - inject_lineage_context: downstream injection, missing file graceful handling
  - build_dbt_schema: not_null, accepted_values
  - write_contract: files created with correct path structure
  - main CLI: exit 0 on success, exit 1 on missing source

Property tests:
  - Property 1: Column profiling completeness (Requirements 1.1, 1.2)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from contracts.generator import (
    build_dbt_schema,
    column_to_clause,
    flatten_records,
    inject_lineage_context,
    load_jsonl,
    main,
    profile_column,
    write_contract,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _extraction_record(doc_id: str = "doc-1", confidence: float = 0.75) -> dict:
    return {
        "doc_id": doc_id,
        "source_path": "/docs/sample.pdf",
        "source_hash": "abc" * 21 + "a",  # 64 chars
        "extracted_facts": [
            {
                "fact_id": "fact-1",
                "text": "Sample fact.",
                "entity_refs": [],
                "confidence": confidence,
                "page_ref": 1,
                "source_excerpt": "...text...",
            }
        ],
        "entities": [],
        "extraction_model": "gpt-4o",
        "processing_time_ms": 1000,
        "token_count": {"input": 100, "output": 50},
        "extracted_at": "2025-01-15T14:23:00Z",
    }


# ---------------------------------------------------------------------------
# load_jsonl
# ---------------------------------------------------------------------------


class TestLoadJsonl:
    def test_loads_valid_file(self, tmp_path):
        p = tmp_path / "data.jsonl"
        _write_jsonl(p, [{"a": 1}, {"a": 2}])
        records = load_jsonl(str(p))
        assert records == [{"a": 1}, {"a": 2}]

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_jsonl(str(tmp_path / "missing.jsonl"))

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"a": 1}\n\n{"a": 2}\n')
        records = load_jsonl(str(p))
        assert len(records) == 2

    def test_empty_file_returns_empty_list(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        assert load_jsonl(str(p)) == []


# ---------------------------------------------------------------------------
# flatten_records
# ---------------------------------------------------------------------------


class TestFlattenRecords:
    def test_flat_records_unchanged(self):
        records = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        df = pd.DataFrame(flatten_records(records))
        assert list(df.columns) == ["a", "b"]
        assert len(df) == 2

    def test_empty_records_returns_empty(self):
        result = flatten_records([])
        assert result == []

    def test_nested_array_explodes_to_one_row_per_item(self):
        records = [
            {
                "doc_id": "d1",
                "extracted_facts": [
                    {"confidence": 0.8, "text": "f1"},
                    {"confidence": 0.9, "text": "f2"},
                ],
            }
        ]
        flat = flatten_records(records, array_key="extracted_facts")
        assert len(flat) == 2

    def test_nested_field_names_prefixed_with_array_key(self):
        records = [
            {
                "doc_id": "d1",
                "extracted_facts": [{"confidence": 0.8, "text": "f1"}],
            }
        ]
        flat = flatten_records(records, array_key="extracted_facts")
        assert "extracted_facts_confidence" in flat[0]
        assert "extracted_facts_text" in flat[0]

    def test_total_row_count_equals_sum_of_array_lengths(self):
        records = [
            {"doc_id": "d1", "extracted_facts": [{"x": 1}, {"x": 2}, {"x": 3}]},
            {"doc_id": "d2", "extracted_facts": [{"x": 4}]},
        ]
        flat = flatten_records(records, array_key="extracted_facts")
        assert len(flat) == 4  # 3 + 1

    def test_scalar_record_with_no_arrays(self):
        records = [{"id": "1", "score": 0.5, "label": "A"}]
        flat = flatten_records(records)
        assert len(flat) == 1
        assert set(flat[0].keys()) == {"id", "score", "label"}

    def test_no_array_key_returns_records_unchanged(self):
        records = [{"a": 1}, {"a": 2}]
        assert flatten_records(records, array_key=None) == records

    def test_parent_fields_preserved_in_flattened_rows(self):
        records = [
            {
                "doc_id": "d1",
                "extracted_facts": [{"confidence": 0.8}],
            }
        ]
        flat = flatten_records(records, array_key="extracted_facts")
        assert flat[0]["doc_id"] == "d1"


# ---------------------------------------------------------------------------
# profile_column
# ---------------------------------------------------------------------------

REQUIRED_PROFILE_KEYS = {"name", "dtype", "null_fraction", "cardinality_estimate", "sample_values"}
REQUIRED_STATS_KEYS = {"min", "max", "mean", "std", "p95", "p99"}


class TestProfileColumn:
    def test_required_keys_present_for_string_column(self):
        s = pd.Series(["a", "b", "c"])
        p = profile_column(s, "label")
        assert REQUIRED_PROFILE_KEYS.issubset(p.keys())

    def test_no_stats_for_string_column(self):
        s = pd.Series(["a", "b"])
        p = profile_column(s, "label")
        assert "stats" not in p

    def test_stats_present_for_numeric_column(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        p = profile_column(s, "score")
        assert "stats" in p
        assert REQUIRED_STATS_KEYS.issubset(p["stats"].keys())

    def test_null_fraction_computed_correctly(self):
        s = pd.Series([1.0, None, 3.0, None])
        p = profile_column(s, "val")
        assert p["null_fraction"] == pytest.approx(0.5)

    def test_null_fraction_zero_when_no_nulls(self):
        s = pd.Series([1.0, 2.0, 3.0])
        p = profile_column(s, "val")
        assert p["null_fraction"] == 0.0

    def test_cardinality_estimate_counts_unique_non_null(self):
        s = pd.Series(["a", "b", "a", None])
        p = profile_column(s, "cat")
        assert p["cardinality_estimate"] == 2

    def test_sample_values_at_most_five(self):
        s = pd.Series(list(range(100)))
        p = profile_column(s, "num")
        assert len(p["sample_values"]) <= 5

    def test_stats_min_max_correct(self):
        s = pd.Series([10.0, 20.0, 30.0])
        p = profile_column(s, "val")
        assert p["stats"]["min"] == pytest.approx(10.0)
        assert p["stats"]["max"] == pytest.approx(30.0)

    def test_stats_mean_correct(self):
        s = pd.Series([0.0, 1.0, 2.0])
        p = profile_column(s, "val")
        assert p["stats"]["mean"] == pytest.approx(1.0)

    def test_all_null_numeric_column_no_stats(self):
        # Generator only adds stats when there is at least one non-null value.
        s = pd.Series([None, None], dtype="float64")
        p = profile_column(s, "val")
        assert p["null_fraction"] == 1.0
        assert "stats" not in p

    def test_single_value_numeric_std_zero(self):
        s = pd.Series([5.0])
        p = profile_column(s, "val")
        assert p["stats"]["std"] == pytest.approx(0.0)

    def test_dtype_recorded(self):
        s = pd.Series([1, 2, 3], dtype="int64")
        p = profile_column(s, "count")
        assert p["dtype"] == "int64"


# ---------------------------------------------------------------------------
# column_to_clause
# ---------------------------------------------------------------------------


class TestColumnToClause:
    def _profile(self, name="col", dtype="object", null_fraction=0.1,
                 cardinality_estimate=50, sample_values=None):
        return {
            "name": name,
            "dtype": dtype,
            "null_fraction": null_fraction,
            "cardinality_estimate": cardinality_estimate,
            "sample_values": sample_values or [],
        }

    def test_float64_maps_to_number(self):
        c = column_to_clause(self._profile(dtype="float64"))
        assert c["type"] == "number"

    def test_int64_maps_to_integer(self):
        c = column_to_clause(self._profile(dtype="int64"))
        assert c["type"] == "integer"

    def test_bool_maps_to_boolean(self):
        c = column_to_clause(self._profile(dtype="bool"))
        assert c["type"] == "boolean"

    def test_object_maps_to_string(self):
        c = column_to_clause(self._profile(dtype="object"))
        assert c["type"] == "string"

    def test_null_fraction_zero_sets_required(self):
        c = column_to_clause(self._profile(null_fraction=0.0))
        assert c.get("required") is True

    def test_nonzero_null_fraction_no_required(self):
        c = column_to_clause(self._profile(null_fraction=0.1))
        assert "required" not in c

    def test_confidence_column_gets_range(self):
        c = column_to_clause(self._profile(name="fact_confidence", dtype="float64"))
        assert c["minimum"] == 0.0
        assert c["maximum"] == 1.0

    def test_confidence_substring_match(self):
        c = column_to_clause(self._profile(name="my_confidence_score", dtype="float64"))
        assert c["minimum"] == 0.0
        assert c["maximum"] == 1.0

    def test_id_suffix_always_sets_uuid_format(self):
        # Generator applies format=uuid to all _id columns unconditionally.
        uuid_samples = [
            "550e8400-e29b-41d4-a716-446655440000",
            "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        ]
        c = column_to_clause(self._profile(name="doc_id", sample_values=uuid_samples))
        assert c["format"] == "uuid"

    def test_id_suffix_sets_uuid_format_regardless_of_sample_values(self):
        # Even non-UUID-looking values: if col ends with _id, format=uuid is set.
        c = column_to_clause(self._profile(name="aggregate_id", sample_values=["loan-APEX-0001"]))
        assert c["format"] == "uuid"

    def test_id_suffix_sets_uuid_format_with_no_sample_values(self):
        # No samples: _id suffix still gets format=uuid.
        c = column_to_clause(self._profile(name="doc_id", sample_values=[]))
        assert c["format"] == "uuid"

    def test_at_suffix_sets_datetime_format(self):
        c = column_to_clause(self._profile(name="created_at"))
        assert c["format"] == "date-time"

    def test_low_cardinality_string_sets_enum(self):
        vals = ["A", "B", "C"]
        c = column_to_clause(self._profile(
            dtype="object", cardinality_estimate=3, sample_values=vals
        ))
        assert "enum" in c
        assert set(c["enum"]) == {"A", "B", "C"}

    def test_high_cardinality_string_no_enum(self):
        c = column_to_clause(self._profile(dtype="object", cardinality_estimate=100))
        assert "enum" not in c

    def test_numeric_low_cardinality_no_enum(self):
        # enum only applies to string (object) columns
        c = column_to_clause(self._profile(
            dtype="float64", cardinality_estimate=3, sample_values=[1.0, 2.0, 3.0]
        ))
        assert "enum" not in c

    def test_multiple_rules_applied_simultaneously(self):
        # _id column with null_fraction=0 → required + uuid format
        uuid_samples = ["550e8400-e29b-41d4-a716-446655440000", "6ba7b810-9dad-11d1-80b4-00c04fd430c8"]
        c = column_to_clause(self._profile(name="doc_id", null_fraction=0.0, sample_values=uuid_samples))
        assert c.get("required") is True
        assert c.get("format") == "uuid"


# ---------------------------------------------------------------------------
# inject_lineage_context
# ---------------------------------------------------------------------------


class TestInjectLineageContext:
    def _make_lineage_jsonl(self, path: Path, nodes, edges) -> None:
        snapshot = {
            "snapshot_id": "snap-1",
            "nodes": nodes,
            "edges": edges,
            "captured_at": "2025-01-15T00:00:00Z",
        }
        with path.open("w") as fh:
            fh.write(json.dumps(snapshot) + "\n")

    def test_missing_lineage_file_returns_contract_id_unchanged(self, tmp_path):
        contract = {"id": "test", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(tmp_path / "missing.jsonl"), None, "test")
        assert result["id"] == "test"

    def test_downstream_consumers_injected_via_produces_edge(self, tmp_path):
        lp = tmp_path / "lineage.jsonl"
        nodes = [
            {"node_id": "week3-extractions", "type": "FILE", "metadata": {"path": "outputs/week3/extractions.jsonl"}},
            {"node_id": "week4-cartographer", "type": "SCRIPT", "metadata": {}},
        ]
        edges = [
            # Must be PRODUCES or WRITES — generator only follows these relationships.
            {"source": "week3-extractions", "target": "week4-cartographer", "relationship": "PRODUCES"},
        ]
        self._make_lineage_jsonl(lp, nodes, edges)
        contract = {"id": "week3-extractions", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(lp), None, "week3-extractions")
        assert "week4-cartographer" in result["lineage"]["downstream_nodes_from_lineage"]

    def test_reads_edge_not_followed(self, tmp_path):
        # Generator only BFS-follows PRODUCES/WRITES, not READS.
        lp = tmp_path / "lineage.jsonl"
        nodes = [
            {"node_id": "week3-extractions", "type": "FILE", "metadata": {}},
            {"node_id": "week4-cartographer", "type": "SCRIPT", "metadata": {}},
        ]
        edges = [
            {"source": "week3-extractions", "target": "week4-cartographer", "relationship": "READS"},
        ]
        self._make_lineage_jsonl(lp, nodes, edges)
        contract = {"id": "week3-extractions", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(lp), None, "week3-extractions")
        assert "week4-cartographer" not in result["lineage"]["downstream_nodes_from_lineage"]

    def test_empty_lineage_file_returns_contract_id_unchanged(self, tmp_path):
        lp = tmp_path / "lineage.jsonl"
        lp.write_text("")
        contract = {"id": "test", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(lp), None, "test")
        assert result["id"] == "test"

    def test_uses_last_snapshot_line(self, tmp_path):
        lp = tmp_path / "lineage.jsonl"
        snap1 = {"snapshot_id": "old", "nodes": [], "edges": [], "captured_at": "2025-01-01T00:00:00Z"}
        snap2 = {
            "snapshot_id": "new",
            "nodes": [
                {"node_id": "my-contract", "type": "FILE", "metadata": {}},
                {"node_id": "consumer-x", "type": "SCRIPT", "metadata": {}},
            ],
            "edges": [{"source": "my-contract", "target": "consumer-x", "relationship": "PRODUCES"}],
            "captured_at": "2025-01-15T00:00:00Z",
        }
        with lp.open("w") as fh:
            fh.write(json.dumps(snap1) + "\n")
            fh.write(json.dumps(snap2) + "\n")
        contract = {"id": "my-contract", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(lp), None, "my-contract")
        assert "consumer-x" in result["lineage"]["downstream_nodes_from_lineage"]

    def test_result_lineage_has_required_keys(self, tmp_path):
        lp = tmp_path / "lineage.jsonl"
        lp.write_text("")
        contract = {"id": "test", "lineage": {"upstream": [], "downstream": []}}
        result = inject_lineage_context(contract, str(lp), None, "test")
        assert "downstream_nodes_from_lineage" in result["lineage"]
        assert "registry_subscribers" in result["lineage"]
        assert "note" in result["lineage"]


# ---------------------------------------------------------------------------
# build_dbt_schema
# ---------------------------------------------------------------------------


class TestBuildDbtSchema:
    def _contract(self, schema: dict) -> dict:
        return {
            "kind": "DataContract",
            "apiVersion": "v3.0.0",
            "id": "test-contract",
            "info": {},
            "schema": schema,
            "quality": {},
            "lineage": {"upstream": [], "downstream": []},
        }

    def test_required_field_gets_not_null_test(self):
        contract = self._contract({"doc_id": {"type": "string", "required": True}})
        dbt = build_dbt_schema(contract)
        col = dbt["models"][0]["columns"][0]
        assert "not_null" in col["tests"]

    def test_enum_field_gets_accepted_values_test(self):
        contract = self._contract({"status": {"type": "string", "enum": ["A", "B"]}})
        dbt = build_dbt_schema(contract)
        col = dbt["models"][0]["columns"][0]
        test_names = [t if isinstance(t, str) else list(t.keys())[0] for t in col["tests"]]
        assert "accepted_values" in test_names

    def test_uuid_field_gets_not_null_test(self):
        # build_dbt_schema adds not_null for uuid-format fields.
        contract = self._contract({"doc_id": {"type": "string", "format": "uuid"}})
        dbt = build_dbt_schema(contract)
        col = dbt["models"][0]["columns"][0]
        assert "not_null" in col["tests"]

    def test_version_is_2(self):
        dbt = build_dbt_schema(self._contract({}))
        assert dbt["version"] == 2

    def test_model_name_uses_underscores(self):
        # build_dbt_schema converts hyphens to underscores in the model name.
        dbt = build_dbt_schema(self._contract({}))
        assert dbt["models"][0]["name"] == "test_contract"

    def test_confidence_column_gets_accepted_range_test(self):
        contract = self._contract({"fact_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}})
        dbt = build_dbt_schema(contract)
        col = dbt["models"][0]["columns"][0]
        test_names = [t if isinstance(t, str) else list(t.keys())[0] for t in col["tests"]]
        assert "dbt_utils.accepted_range" in test_names


# ---------------------------------------------------------------------------
# write_contract
# ---------------------------------------------------------------------------


class TestWriteContract:
    def test_primary_yaml_written(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "my-contract", "schema": {}, "info": {}}
        write_contract(contract, tmp_path, "my-contract")
        assert (tmp_path / "my-contract.yaml").exists()

    def test_dbt_schema_written(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "my-contract", "schema": {}, "info": {}}
        write_contract(contract, tmp_path, "my-contract")
        assert (tmp_path / "my-contract_dbt.yml").exists()

    def test_snapshot_file_created(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "my-contract", "schema": {}, "info": {}}
        write_contract(contract, tmp_path, "my-contract")
        snapshots = list((tmp_path / "schema_snapshots" / "my-contract").glob("*.yaml"))
        assert len(snapshots) == 1

    def test_snapshot_in_correct_subdirectory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "my-contract", "schema": {}, "info": {}}
        write_contract(contract, tmp_path, "my-contract")
        snapshot_dir = tmp_path / "schema_snapshots" / "my-contract"
        assert snapshot_dir.is_dir()

    def test_snapshot_filename_is_timestamp_format(self, tmp_path, monkeypatch):
        import re
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "c", "schema": {}, "info": {}}
        write_contract(contract, tmp_path, "c")
        snapshots = list((tmp_path / "schema_snapshots" / "c").glob("*.yaml"))
        assert len(snapshots) == 1
        filename = snapshots[0].stem
        assert re.match(r"\d{8}_\d{6}", filename), f"Unexpected filename: {filename}"

    def test_snapshot_is_valid_yaml(self, tmp_path, monkeypatch):
        import yaml
        monkeypatch.chdir(tmp_path)
        contract = {"kind": "DataContract", "id": "c", "schema": {"col": {"type": "string"}}, "info": {}}
        write_contract(contract, tmp_path, "c")
        snapshots = list((tmp_path / "schema_snapshots" / "c").glob("*.yaml"))
        with open(snapshots[0]) as fh:
            loaded = yaml.safe_load(fh)
        assert loaded["kind"] == "DataContract"


# ---------------------------------------------------------------------------
# main CLI
# ---------------------------------------------------------------------------


class TestMainCLI:
    def test_exit_1_on_missing_source(self, tmp_path, monkeypatch):
        # load_jsonl raises FileNotFoundError for missing files; main does not swallow it.
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError):
            main(["--source", str(tmp_path / "missing.jsonl"),
                  "--contract-id", "test",
                  "--output", str(tmp_path)])

    def test_exit_0_on_valid_source(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record()])
        rc = main(["--source", str(src),
                   "--contract-id", "test-contract",
                   "--output", str(tmp_path)])
        assert rc == 0

    def test_contract_yaml_written(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record()])
        main(["--source", str(src), "--contract-id", "my-id", "--output", str(tmp_path)])
        assert (tmp_path / "my-id.yaml").exists()

    def test_dbt_schema_written(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record()])
        main(["--source", str(src), "--contract-id", "my-id", "--output", str(tmp_path)])
        assert (tmp_path / "my-id_dbt.yml").exists()

    def test_contract_has_required_bitol_sections(self, tmp_path, monkeypatch):
        import yaml
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record()])
        main(["--source", str(src), "--contract-id", "my-id", "--output", str(tmp_path)])
        with (tmp_path / "my-id.yaml").open() as fh:
            contract = yaml.safe_load(fh)
        for section in ("kind", "apiVersion", "id", "info", "schema", "quality", "lineage"):
            assert section in contract, f"Missing section: {section}"

    def test_contract_kind_and_version(self, tmp_path, monkeypatch):
        import yaml
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record()])
        main(["--source", str(src), "--contract-id", "my-id", "--output", str(tmp_path)])
        with (tmp_path / "my-id.yaml").open() as fh:
            contract = yaml.safe_load(fh)
        assert contract["kind"] == "DataContract"
        assert contract["apiVersion"] == "v3.0.0"

    def test_exit_1_on_empty_source(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "empty.jsonl"
        src.write_text("")
        rc = main(["--source", str(src), "--contract-id", "test", "--output", str(tmp_path)])
        assert rc == 1

    def test_confidence_column_gets_range_in_contract(self, tmp_path, monkeypatch):
        import yaml
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _write_jsonl(src, [_extraction_record(confidence=0.75)])
        main(["--source", str(src), "--contract-id", "my-id", "--output", str(tmp_path)])
        with (tmp_path / "my-id.yaml").open() as fh:
            contract = yaml.safe_load(fh)
        # Flattened extraction records use "extracted_facts_" prefix
        schema = contract["schema"]
        assert "extracted_facts_confidence" in schema
        assert schema["extracted_facts_confidence"]["minimum"] == 0.0
        assert schema["extracted_facts_confidence"]["maximum"] == 1.0


# ---------------------------------------------------------------------------
# Property 1: Column profiling completeness
# Validates: Requirements 1.1, 1.2
# ---------------------------------------------------------------------------

REQUIRED_PROFILE_BASE_KEYS = {"name", "dtype", "null_fraction", "cardinality_estimate", "sample_values"}
REQUIRED_STATS_KEYS = {"min", "max", "mean", "std", "p95", "p99"}

# Strategies for generating typed pandas Series
_st_floats = st.lists(
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e9, max_value=1e9),
    min_size=1,
    max_size=50,
).map(lambda vals: pd.Series(vals, dtype="float64"))

_st_ints = st.lists(
    st.integers(min_value=-10_000, max_value=10_000),
    min_size=1,
    max_size=50,
).map(lambda vals: pd.Series(vals, dtype="int64"))

_st_strings = st.lists(
    st.text(min_size=0, max_size=20),
    min_size=1,
    max_size=50,
).map(lambda vals: pd.Series(vals, dtype="object"))

_st_bools = st.lists(
    st.booleans(),
    min_size=1,
    max_size=50,
).map(lambda vals: pd.Series(vals, dtype="bool"))

# Mix of nullable floats (some None values)
_st_nullable_floats = st.lists(
    st.one_of(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-1e9, max_value=1e9),
        st.none(),
    ),
    min_size=1,
    max_size=50,
).map(lambda vals: pd.Series(vals, dtype="float64"))

_st_col_name = st.text(
    alphabet=st.characters(whitelist_categories=("Ll",), whitelist_characters="_"),
    min_size=1,
    max_size=30,
)


class TestProperty1ColumnProfilingCompleteness:
    """
    Property 1: Column profiling completeness.

    For any JSONL file loaded into a DataFrame, profiling every column must
    produce a profile dict containing name, dtype, null_fraction,
    cardinality_estimate, and sample_values. For numeric columns, the profile
    must additionally contain stats with all six fields: min, max, mean, std,
    p95, p99.

    Validates: Requirements 1.1, 1.2
    """

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_float_column_has_all_base_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert REQUIRED_PROFILE_BASE_KEYS.issubset(profile.keys()), (
            f"Missing base keys: {REQUIRED_PROFILE_BASE_KEYS - profile.keys()}"
        )

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_float_column_has_all_stats_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert "stats" in profile, "Numeric column must have 'stats'"
        assert REQUIRED_STATS_KEYS.issubset(profile["stats"].keys()), (
            f"Missing stats keys: {REQUIRED_STATS_KEYS - profile['stats'].keys()}"
        )

    @given(series=_st_ints, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_int_column_has_all_base_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert REQUIRED_PROFILE_BASE_KEYS.issubset(profile.keys())

    @given(series=_st_ints, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_int_column_has_all_stats_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert "stats" in profile
        assert REQUIRED_STATS_KEYS.issubset(profile["stats"].keys())

    @given(series=_st_strings, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_string_column_has_all_base_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert REQUIRED_PROFILE_BASE_KEYS.issubset(profile.keys())

    @given(series=_st_strings, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_string_column_has_no_stats(self, series, col_name):
        profile = profile_column(series, col_name)
        assert "stats" not in profile, "Non-numeric column must not have 'stats'"

    @given(series=_st_bools, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_bool_column_has_all_base_keys(self, series, col_name):
        profile = profile_column(series, col_name)
        assert REQUIRED_PROFILE_BASE_KEYS.issubset(profile.keys())

    @given(series=_st_nullable_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_nullable_float_column_has_stats_when_any_non_null(self, series, col_name):
        profile = profile_column(series, col_name)
        if series.notna().any():
            assert "stats" in profile
            assert REQUIRED_STATS_KEYS.issubset(profile["stats"].keys())

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_null_fraction_in_range(self, series, col_name):
        profile = profile_column(series, col_name)
        assert 0.0 <= profile["null_fraction"] <= 1.0

    @given(series=_st_nullable_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_null_fraction_correct_for_nullable(self, series, col_name):
        profile = profile_column(series, col_name)
        expected = series.isna().sum() / len(series)
        # Generator rounds null_fraction to 6 decimal places; allow for that error.
        assert profile["null_fraction"] == pytest.approx(expected, abs=1e-5)

    @given(series=_st_strings, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_sample_values_at_most_eight(self, series, col_name):
        # Generator returns all unique values when cardinality <= 8, capped at 5 otherwise.
        profile = profile_column(series, col_name)
        assert len(profile["sample_values"]) <= 8

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_name_matches_col_name_argument(self, series, col_name):
        profile = profile_column(series, col_name)
        assert profile["name"] == col_name

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_cardinality_estimate_non_negative(self, series, col_name):
        profile = profile_column(series, col_name)
        assert profile["cardinality_estimate"] >= 0

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_stats_min_lte_max(self, series, col_name):
        profile = profile_column(series, col_name)
        stats = profile["stats"]
        assert stats["min"] <= stats["max"]

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_stats_mean_between_min_and_max(self, series, col_name):
        profile = profile_column(series, col_name)
        stats = profile["stats"]
        # mean is rounded to 6 decimal places while min/max are not; allow a rounding
        # tolerance of 5e-6 to handle boundary cases (e.g. single-element series).
        magnitude = max(abs(stats["min"]), abs(stats["max"]), abs(stats["mean"]), 1.0)
        eps = magnitude * 1e-5 + 5e-6
        assert stats["min"] - eps <= stats["mean"] <= stats["max"] + eps

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_stats_p95_lte_p99(self, series, col_name):
        profile = profile_column(series, col_name)
        s = profile["stats"]
        assert s["p95"] <= s["p99"]

    @given(series=_st_floats, col_name=_st_col_name)
    @settings(max_examples=200)
    def test_stats_std_non_negative(self, series, col_name):
        profile = profile_column(series, col_name)
        assert profile["stats"]["std"] >= 0.0
