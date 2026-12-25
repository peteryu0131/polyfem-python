from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import site
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "tools" / "generate_polyfem_api.py"
GENERATOR_SCRIPT = ROOT / "python-from-jse" / "tools" / "generate_with_overrides.py"
POLYFEM_SOURCE_DIR = ROOT / "polyfem"
POLYFEM_SCHEMA_FILE = POLYFEM_SOURCE_DIR / "json-specs" / "input-spec.json"
GENERATED_DIR = ROOT / "python" / "polyfempy" / "generated_api"


EXPECTED_GENERATOR_COMMAND = [
    sys.executable,
    str(GENERATOR_SCRIPT),
    "--schema-file",
    str(POLYFEM_SCHEMA_FILE),
    "--output-file",
    str(GENERATED_DIR / "generated_class.py"),
    "--api-output-file",
    str(GENERATED_DIR / "generated_api.py"),
    "--manifest-dir",
    str(GENERATED_DIR),
    "--overrides",
    str(ROOT / "generator-config" / "builder.json"),
    "--backend-export",
    str(ROOT / "generator-config" / "backend_export.json"),
    "--relationships",
    str(ROOT / "generator-config" / "id_relationships.json"),
    "--api-aliases",
    str(ROOT / "generator-config" / "api_aliases.json"),
    "--model-entry",
    "polyfem.model",
]


def import_workflow(module_name: str = "generate_polyfem_api_for_test"):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeneratePolyfemApiWorkflowTests(unittest.TestCase):
    def test_default_workflow_runs_generator_from_repo_root(self):
        workflow = import_workflow()

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow, "missing_required_paths", return_value=[]),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main([])

        self.assertEqual(0, result)
        self.assertEqual(
            [
                EXPECTED_GENERATOR_COMMAND,
            ],
            [call.args[0] for call in run_mock.call_args_list],
        )
        self.assertEqual(
            [ROOT],
            [call.kwargs["cwd"] for call in run_mock.call_args_list],
        )

    def test_polyfem_source_dir_override_changes_schema_location(self):
        workflow = import_workflow()
        custom_source_dir = ROOT / "custom-polyfem-source"
        custom_schema_file = custom_source_dir / "json-specs" / "input-spec.json"

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow, "missing_required_paths", return_value=[]),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main([
                    "--polyfem-source-dir",
                    str(custom_source_dir),
                ])

        self.assertEqual(0, result)
        self.assertIn(
            str(custom_schema_file),
            run_mock.call_args_list[0].args[0],
        )

    def test_include_spec_dir_is_forwarded_to_generator(self):
        workflow = import_workflow()
        include_dir = ROOT / "custom-linked-specs"

        with (
            mock.patch.object(
                workflow,
                "resolve_include_spec_dirs",
                return_value=[include_dir],
            ),
            mock.patch.object(workflow, "missing_required_paths", return_value=[]),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main([
                    "--include-spec-dir",
                    str(include_dir),
                ])

        self.assertEqual(0, result)
        self.assertIn(
            str(include_dir),
            run_mock.call_args_list[0].args[0],
        )

    def test_resolved_schema_file_skips_polysolve_cache_resolution(self):
        workflow = import_workflow()
        resolved_schema_file = ROOT / "build" / "polyfem-resolved-spec.json"

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs") as resolve_mock,
            mock.patch.object(workflow, "missing_required_paths", return_value=[]) as missing_mock,
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main([
                    "--resolved-schema-file",
                    str(resolved_schema_file),
                ])

        self.assertEqual(0, result)
        resolve_mock.assert_not_called()
        missing_mock.assert_called_once_with(
            resolved_schema_file,
            [],
            require_linked_specs=False,
        )
        generator_command = run_mock.call_args_list[0].args[0]
        self.assertIn(str(resolved_schema_file), generator_command)
        self.assertNotIn(str(POLYFEM_SCHEMA_FILE), generator_command)
        self.assertNotIn("--include-spec-dir", generator_command)

    def test_resolved_schema_file_keeps_explicit_include_dirs_without_cache_resolution(self):
        workflow = import_workflow()
        resolved_schema_file = ROOT / "build" / "polyfem-resolved-spec.json"
        include_dir = ROOT / "custom-linked-specs"

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs") as resolve_mock,
            mock.patch.object(workflow, "missing_required_paths", return_value=[]),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main([
                    "--resolved-schema-file",
                    str(resolved_schema_file),
                    "--include-spec-dir",
                    str(include_dir),
                ])

        self.assertEqual(0, result)
        resolve_mock.assert_not_called()
        generator_command = run_mock.call_args_list[0].args[0]
        self.assertIn(str(resolved_schema_file), generator_command)
        self.assertIn("--include-spec-dir", generator_command)
        self.assertIn(str(include_dir), generator_command)

    def test_missing_resolved_schema_file_points_to_build_dump(self):
        workflow = import_workflow()
        resolved_schema_file = ROOT / "build" / "polyfem-resolved-spec.json"

        def fake_exists(path: Path) -> bool:
            return path != resolved_schema_file

        with (
            mock.patch.object(workflow.Path, "exists", fake_exists),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = workflow.main([
                    "--resolved-schema-file",
                    str(resolved_schema_file),
                ])

        self.assertEqual(1, result)
        self.assertIn("--resolved-schema-file", stderr.getvalue())
        self.assertIn("embedded/resolved spec", stderr.getvalue())
        run_mock.assert_not_called()

    def test_missing_linked_solver_specs_are_cached_from_polysolve_pin(self):
        workflow = import_workflow()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            polyfem_source_dir = tmp_dir / "polyfem"
            json_spec_dir = polyfem_source_dir / "json-specs"
            cmake_dir = polyfem_source_dir / "cmake" / "recipes"
            cache_dir = tmp_dir / "build" / "polysolve-json-specs"
            json_spec_dir.mkdir(parents=True)
            cmake_dir.mkdir(parents=True)
            schema_file = json_spec_dir / "input-spec.json"
            schema_file.write_text("{}", encoding="utf-8")
            cache_dir.mkdir(parents=True)
            for name in workflow.LINKED_SOLVER_SPEC_FILES:
                (cache_dir / name).write_text("old unversioned spec", encoding="utf-8")

            def fake_urlretrieve(url, target):
                Path(target).write_text(url, encoding="utf-8")

            with (
                mock.patch.object(workflow, "POLYSOLVE_SPEC_CACHE_DIR", cache_dir),
                mock.patch.object(workflow.urllib.request, "urlretrieve", side_effect=fake_urlretrieve) as download,
            ):
                for revision, downloads in [("abc123", 2), ("def456", 4), ("abc123", 4)]:
                    (cmake_dir / "polysolve.cmake").write_text(
                        f'CPMAddPackage("gh:polyfem/polysolve#{revision}")', encoding="utf-8"
                    )
                    dirs = workflow.resolve_include_spec_dirs(schema_file, [], polyfem_source_dir)
                    self.assertEqual([cache_dir / revision], dirs)
                    self.assertEqual(downloads, download.call_count)
                    for name in workflow.LINKED_SOLVER_SPEC_FILES:
                        self.assertEqual(
                            f"https://raw.githubusercontent.com/polyfem/polysolve/{revision}/{name}",
                            (dirs[0] / name).read_text(encoding="utf-8"),
                        )

    def test_check_workflow_runs_backend_free_checks_after_generation(self):
        workflow = import_workflow()

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow, "missing_required_paths", return_value=[]),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            run_mock.return_value = mock.Mock(returncode=0)

            with contextlib.redirect_stdout(io.StringIO()):
                result = workflow.main(["--check"])

        self.assertEqual(0, result)
        self.assertEqual(
            [
                EXPECTED_GENERATOR_COMMAND,
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "tests/test_examples_public_surface.py",
                    "tests/test_generated_api_example.py",
                ],
            ],
            [call.args[0] for call in run_mock.call_args_list],
        )
        self.assertEqual(
            [ROOT, ROOT],
            [call.kwargs["cwd"] for call in run_mock.call_args_list],
        )
        self.assertNotIn("regenerate_and_test.py", str(run_mock.call_args_list))

    def test_workflow_reports_missing_required_directory(self):
        workflow = import_workflow()

        def fake_exists(path: Path) -> bool:
            return path != ROOT / "python-from-jse"

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow.Path, "exists", fake_exists),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = workflow.main([])

        self.assertEqual(1, result)
        self.assertIn("Missing required path", stderr.getvalue())
        self.assertIn("python-from-jse", stderr.getvalue())
        self.assertIn("submodule", stderr.getvalue())
        run_mock.assert_not_called()

    def test_missing_polyfem_schema_points_to_submodule_setup(self):
        workflow = import_workflow()

        def fake_exists(path: Path) -> bool:
            return path != POLYFEM_SCHEMA_FILE

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow.Path, "exists", fake_exists),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = workflow.main([])

        self.assertEqual(1, result)
        self.assertIn("polyfem", stderr.getvalue())
        self.assertIn("submodule", stderr.getvalue())
        run_mock.assert_not_called()

    def test_missing_linked_solver_spec_points_to_include_spec_dir(self):
        workflow = import_workflow()

        def fake_exists(path: Path) -> bool:
            return path not in {
                POLYFEM_SCHEMA_FILE.parent / "linear-solver-spec.json",
                POLYFEM_SCHEMA_FILE.parent / "nonlinear-solver-spec.json",
            }

        with (
            mock.patch.object(workflow, "resolve_include_spec_dirs", return_value=[]),
            mock.patch.object(workflow.Path, "exists", fake_exists),
            mock.patch.object(workflow.subprocess, "run") as run_mock,
        ):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = workflow.main([])

        self.assertEqual(1, result)
        self.assertIn("linear-solver-spec.json", stderr.getvalue())
        self.assertIn("--include-spec-dir", stderr.getvalue())
        run_mock.assert_not_called()


def test_curve_load_extension_from_spec_and_relationships(tmp_path, monkeypatch):
    workflow = import_workflow()
    specs = POLYFEM_SCHEMA_FILE.parent
    revision = workflow._polysolve_revision_from_recipe(POLYFEM_SOURCE_DIR)
    if not revision:
        pytest.skip("The PolyFEM spec and its pinned PolySolve revision are required")
    solver_specs = workflow.POLYSOLVE_SPEC_CACHE_DIR / revision
    if not workflow._linked_solver_specs_are_available([specs, solver_specs]):
        pytest.skip("Generate the PolyFEM API first to cache the linked solver specs")

    package = tmp_path / "python"
    shutil.copytree(ROOT / "python", package, ignore=shutil.ignore_patterns(
        "generated_api", "__pycache__", "*.pyd", "*.dll", "*.so", "*.egg-info"))
    config_dir = tmp_path / "generator-config"
    shutil.copytree(ROOT / "generator-config", config_dir)
    monkeypatch.setattr(workflow, "GENERATED_DIR", package / "polyfempy/generated_api")
    monkeypatch.setattr(workflow, "GENERATOR_CONFIG_DIR", config_dir)

    schema = json.loads(POLYFEM_SCHEMA_FILE.read_text(encoding="utf-8"))
    curve = "/geometry/*/curve_selection"
    loads = "/boundary_conditions/curve_loads"
    next(entry for entry in schema if entry["pointer"] == curve).update(type="list", default="skip")
    next(entry for entry in schema if entry["pointer"] == "/boundary_conditions")["optional"].append("curve_loads")
    schema.extend([
        {"pointer": curve + "/*", "type": "object", "#type_name": "segment", "required": ["id", "start", "end"]},
        {"pointer": loads, "type": "list"},
        {"pointer": loads + "/*", "type": "object", "required": ["id", "value"]},
    ])
    for section in (curve, loads):
        schema.append({"pointer": section + "/*/id", "type": "int", "min": 1})
    for vector in (curve + "/*/start", curve + "/*/end", loads + "/*/value"):
        schema.extend([{"pointer": vector, "type": "list", "min": 3, "max": 3},
                       {"pointer": vector + "/*", "type": "float"}])
    schema_file = tmp_path / "input-spec.json"
    schema_file.write_text(json.dumps(schema), encoding="utf-8")
    rules_file = config_dir / "id_relationships.json"
    rules = json.loads(rules_file.read_text(encoding="utf-8"))
    rules["curve"]["methods"] = {"line_load": "boundary_conditions.curve_loads[*].id"}
    rules_file.write_text(json.dumps(rules), encoding="utf-8")
    (command, cwd, _), = workflow.workflow_steps(False, schema_file=schema_file, include_spec_dirs=[specs, solver_specs])
    subprocess.run(command, cwd=cwd, check=True)

    probe = tmp_path / "curve_example.py"
    probe.write_text("""
from pathlib import Path
import sys
from typing import get_type_hints

package = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(package))
sys.path.extend(sys.argv[2:])
import polyfem
import polyfempy

assert Path(polyfem.__file__).resolve().is_relative_to(package)
assert Path(polyfempy.__file__).resolve().is_relative_to(package)

mesh = "polyfem-data/contact/meshes/3D/simple/cube.msh"
a, b, c = [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5]
force = [0, 0, -10]
model = polyfem.model()
block = model.mesh(mesh=mesh)
edge = block.curve_segment(start=a, end=b)
assert get_type_hints(block.curve_segment)["return"] is type(edge)
edge.line_load(value=force)
block.curve_segment(start=a, end=b).line_load(value=force)
block.curve_segment(start=b, end=c).line_load(value=force)

segments = [{"id": 1, "start": a, "end": b}, {"id": 2, "start": b, "end": c}]
loads = [{"id": 1, "value": force}, {"id": 2, "value": force}]
manual = polyfem.config(geometry=[polyfem.mesh(mesh=mesh, curve_selection=segments)],
                        boundary_conditions=polyfem.boundary_conditions(curve_loads=loads))
cfg = model.config().as_dict()
assert cfg["geometry"][0]["curve_selection"] == segments
assert cfg["boundary_conditions"]["curve_loads"] == loads
assert cfg == manual.as_dict()
""", encoding="utf-8")
    # Load the generated test package without running editable install hooks.
    subprocess.run(
        [sys.executable, "-I", "-S", str(probe), str(package), *site.getsitepackages()],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    unittest.main()
