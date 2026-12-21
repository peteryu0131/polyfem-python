"""Check the packaged optimization rules independently of FEM or PyTorch."""

import json
import runpy
from pathlib import Path

import pytest

from polyfempy.differentiable_api import _optimization_schema_data as schema
from tools import generate_optimization_schema as generate

SOURCE = Path(__file__).resolve().parents[1] / "polyfem/json-specs/opt-input-spec.json"
MAPPING = "/variable_to_simulation/*"
COMPOSITION = MAPPING + "/composition/*"


def test_snapshot_preserves_all_rules_and_enum_order():
    generate.main(["--check"])
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    fields = {}
    for row in rows:
        fields.setdefault(row["pointer"], []).append(row)

    for pointer, variants in (
        (MAPPING, schema.PARAMETER_MAPPINGS),
        (COMPOSITION, schema.COMPOSITIONS),
    ):
        names = fields[pointer + "/type"][0]["options"]
        assert list(variants) == names
        definitions = fields.pop(pointer)
        assert len(variants) == len(definitions)
        for rule in definitions:
            assert variants[rule["type_name"]] == rule

    # Compare every alternative, including the two object forms of parameters/*/number.
    assert schema.FIELDS == fields


@pytest.mark.parametrize("pointer", [MAPPING, COMPOSITION])
def test_new_type_and_fields_follow_spec_without_editing_python(tmp_path, pointer):
    source = tmp_path / "opt-input-spec.json"
    output = tmp_path / "snapshot.py"
    args = ["--schema-file", str(source), "--output-file", str(output)]
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    source.write_text(json.dumps(rows), encoding="utf-8")
    generate.main(args)
    original = output.read_bytes()

    # The enum order can differ from the order of object definitions.
    enum = next(r for r in rows if r["pointer"] == pointer + "/type")
    enum["options"].insert(0, "new-kind")
    rows.extend([
        {"pointer": pointer, "type": "object", "type_name": "new-kind",
         "required": ["type", "gain"], "optional": ["label"]},
        {"pointer": pointer + "/gain", "type": "float", "min": 0, "default": 1.5},
        {"pointer": pointer + "/label", "type": "string"},
    ])
    source.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        generate.main([*args, "--check"])
    assert error.value.code == 1
    assert output.read_bytes() == original

    generate.main(args)
    generate.main([*args, "--check"])
    snapshot = runpy.run_path(str(output))
    variants = snapshot["PARAMETER_MAPPINGS" if pointer == MAPPING else "COMPOSITIONS"]
    assert list(variants) == enum["options"]
    assert variants["new-kind"] == rows[-3]
    assert snapshot["FIELDS"][pointer + "/gain"] == [rows[-2]]
    assert snapshot["FIELDS"][pointer + "/label"] == [rows[-1]]


@pytest.mark.parametrize("defect", ["missing", "duplicate", "duplicate-option"])
def test_inconsistent_spec_leaves_existing_snapshot_intact(tmp_path, defect):
    source = tmp_path / "opt-input-spec.json"
    output = tmp_path / "snapshot.py"
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    rule = next(r for r in rows if r["pointer"] == MAPPING)
    if defect == "missing":
        rows.remove(rule)
    elif defect == "duplicate":
        rows.append(rule)
    else:
        enum = next(r for r in rows if r["pointer"] == MAPPING + "/type")
        enum["options"].append(rule["type_name"])

    source.write_text(json.dumps(rows), encoding="utf-8")
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="variable_to_simulation"):
        generate.main(["--schema-file", str(source), "--output-file", str(output)])
    assert output.read_text(encoding="utf-8") == "previous"
