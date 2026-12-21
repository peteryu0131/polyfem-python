"""Check current examples, not the removed legacy example directories."""

import ast
from importlib.util import find_spec
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DIFF_EXAMPLES = ROOT / "examples" / "differentiable_example"
SOURCE_DIRS = (
    DIFF_EXAMPLES / "samples",
    DIFF_EXAMPLES / "optimizations",
    DIFF_EXAMPLES / "paper_example",
    ROOT / "tools" / "validation",
)
EXAMPLES = sorted(path for folder in SOURCE_DIRS for path in folder.rglob("*.py"))


def test_example_module_resolves_to_the_submodule():
    spec = find_spec("differentiable_example._scene")
    assert spec is not None
    assert Path(spec.origin).samefile(DIFF_EXAMPLES / "_scene.py")
    for folder in SOURCE_DIRS:
        assert any(folder.rglob("*.py")), folder


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_current_example_compiles(path):
    compile(ast.parse(path.read_text(encoding="utf-8")), str(path), "exec")


@pytest.mark.parametrize("kind", ["material", "shape"])
def test_diffdata_original_mesh_gradient_and_three_updates(kind, tmp_path):
    from tools.validation.validate_diffdata import validate

    report = validate(kind, tmp_path / kind)
    assert report["updates"] == 3
    assert report["final"] < report["initial"]
