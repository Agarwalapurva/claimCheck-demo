"""Quality gate logic (no models): floors, skipping, data fingerprint."""
import json

import yaml

from scripts.quality_gate import GATES, check, data_fingerprint


def test_value_below_floor_fails_and_at_floor_passes():
    floors = {"f1": 0.96, "mrr": 0.82}
    assert check("x", {"f1": 0.95, "mrr": 0.82}, floors) == ["x.f1 = 0.950 < 0.960"]
    assert check("x", {"f1": 0.96, "mrr": 0.90}, floors) == []


def test_missing_private_data_skips_instead_of_failing():
    assert check("retrieval", None, {"recall@3": 0.88}) == []


def test_fingerprint_ignores_key_order_but_not_values(tmp_path):
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    a.write_text(json.dumps({"x": 1, "y": [1, 2]}), encoding="utf-8")
    b.write_text(json.dumps({"y": [1, 2], "x": 1}), encoding="utf-8")
    c.write_text(json.dumps({"x": 2, "y": [1, 2]}), encoding="utf-8")
    assert data_fingerprint([a]) == data_fingerprint([b]) != data_fingerprint([c])


def test_gate_file_has_floors_between_0_and_1():
    gates = yaml.safe_load(GATES.read_text(encoding="utf-8"))
    floors = [v for section in ("matching", "retrieval") for v in gates[section].values()]
    assert floors and all(0 < v < 1 for v in floors)
    assert len(gates["data_fingerprint"]) == 12
