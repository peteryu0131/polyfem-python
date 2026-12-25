from pathlib import Path
import json
import site
import subprocess
import sys

import numpy as np
import pytest


_BACKEND_PROBE = """
import hashlib
import json
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys

_, package_root, site_dirs, expected_json, *args = sys.argv
package_dir = Path(package_root).resolve()
expected_package = package_dir / "polyfempy" / "__init__.py"
if not expected_package.is_file():
    raise RuntimeError(f"Selected package is missing: {expected_package}")
sys.path.insert(0, str(package_dir))
sys.path.extend(json.loads(site_dirs))
import polyfempy as pf

package_path = Path(pf.__file__).resolve()
if package_path != expected_package.resolve():
    raise RuntimeError(f"Loaded package {package_path}; expected {expected_package}")
if not pf.cpp_backend_available():
    raise RuntimeError(f"Native backend is unavailable: {pf.cpp_backend_error()}")
native_path = Path(pf._core.__file__).resolve()
if native_path.parent != expected_package.parent.resolve():
    raise RuntimeError(f"Loaded backend outside selected package: {native_path}")
if not any(native_path.name.endswith(suffix) for suffix in EXTENSION_SUFFIXES):
    raise RuntimeError(f"Expected a compiled native extension: {native_path}")

digest = hashlib.sha256()
with native_path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
info = {"package": str(package_path), "native": str(native_path), "sha256": digest.hexdigest()}
expected = json.loads(expected_json)
if expected is not None and info != expected:
    raise RuntimeError(f"Native backend changed between probe and solve: expected {expected}, got {info}")
print(json.dumps(info), flush=True)
"""

_CLI = """
if args:
    from polyfempy.cli import main
    raise SystemExit(main(args))
"""


def _run_backend(package_dir, args, *, cwd, expected_backend=None, action=_CLI):
    # -I ignores PYTHONPATH and the working directory. -S skips editable
    # install hooks in .pth files. Add dependency directories without running them.
    return subprocess.run(
        [
            sys.executable, "-I", "-S", "-c", _BACKEND_PROBE + action,
            str(Path(package_dir).resolve()), json.dumps(site.getsitepackages()),
            json.dumps(expected_backend), *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_expected_error_metrics(config_path: Path) -> tuple[dict[str, float], float]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    tests = payload.get("tests")
    if not isinstance(tests, dict):
        raise AssertionError(f"backend smoke config has no tests block: {config_path}")

    margin = float(tests.get("margin", 1e-8))
    expected = {
        key: float(value)
        for key, value in tests.items()
        if key.startswith("err_") and isinstance(value, (int, float))
    }
    if not expected:
        raise AssertionError(f"backend smoke config has no err_* test metrics: {config_path}")
    return expected, margin


def _load_actual_error_metrics(output_dir: Path) -> dict[str, float]:
    stats_path = output_dir / "sim.json"
    if not stats_path.exists():
        raise AssertionError(f"backend did not write expected stats file: {stats_path}")

    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    return {
        key: float(value)
        for key, value in payload.items()
        if key.startswith("err_") and isinstance(value, (int, float))
    }


@pytest.mark.parametrize(("inherit_geometry", "relative_root"), [(False, None), (True, None), (True, "inputs")])
def test_solve_json_inherits_common_settings(tmp_path, monkeypatch, inherit_geometry, relative_root):
    import polyfempy

    if not polyfempy.cpp_backend_available():
        pytest.skip("Common-file integration requires the native backend")
    monkeypatch.chdir(tmp_path)
    beam = Path(__file__).resolve().parents[1] / "examples/quickstart/beam.obj"
    geometry = [{"mesh": str(beam), "surface_selection": [{"id": 1, "axis": "-x", "position": 0.0}]}]
    shared = {
        "geometry": geometry,
        "boundary_conditions": {"rhs": [0, -1000]},
    }
    local = {
        "materials": {"type": "LinearElasticity", "E": 1e7, "nu": 0.3},
        "boundary_conditions": {"dirichlet_boundary": [{"id": 1, "value": [0, 0]}]},
        "solver": {"linear": {"solver": "Eigen::SimplicialLDLT"}},
    }
    expected = polyfempy.solve(cfg={
        **local, "geometry": geometry,
        "boundary_conditions": {**local["boundary_conditions"], **shared["boundary_conditions"]},
    }).sol
    assert np.max(np.abs(expected)) > 1e-6

    case_dir = tmp_path / "case"
    resources = case_dir / (relative_root or ".")
    resources.mkdir(parents=True)
    (resources / "common.json").write_text(json.dumps(shared), encoding="utf-8")
    if relative_root:
        local["root_path"] = relative_root
    if not inherit_geometry:
        local["geometry"] = geometry
    case = case_dir / "case.json"
    case.write_text(json.dumps({"common": "common.json", **local}), encoding="utf-8")
    np.testing.assert_allclose(polyfempy.solve(cfg=case).sol, expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("override", [False, True])
def test_generated_common_solver_overrides_reach_native_settings(tmp_path, monkeypatch, override):
    import polyfem
    import polyfempy
    from polyfempy.runtime._solve_contract import prepare_canonical_solve_input

    if not polyfempy.cpp_backend_available():
        pytest.skip("Common-file integration requires the native backend")
    monkeypatch.chdir(tmp_path)
    shared = tmp_path / "common.json"
    shared.write_text(json.dumps({"solver": {
        "advanced": {"lump_mass_matrix": True, "lagged_regularization_iterations": 4},
        "nonlinear": {"advanced": {"f_delta_tol": 0.003}},
    }}), encoding="utf-8")
    solver = {"linear": {"solver": "Eigen::SimplicialLDLT"}}
    if override:
        solver["advanced"] = {"lump_mass_matrix": False, "lagged_regularization_iterations": 1}
        solver["nonlinear"] = {"advanced": {"f_delta_tol": 0.0}}
    config = polyfem.config(
        common=str(shared), geometry=[{"mesh": "unused.obj"}],
        materials={"type": "LinearElasticity", "E": 1000, "nu": 0.3}, solver=solver,
    )
    prepared = prepare_canonical_solve_input(cfg=config, vertices=None, cells=None)
    native = polyfempy.Solver()
    native.set_settings(json.dumps(prepared.backend_settings), strict_validation=True)
    actual = json.loads(native.settings())["solver"]

    assert actual["advanced"]["lump_mass_matrix"] is (not override)
    assert actual["advanced"]["lagged_regularization_iterations"] == (1 if override else 4)
    assert actual["nonlinear"]["advanced"]["f_delta_tol"] == (0.0 if override else 0.003)


def test_backend_forward_solve_smoke(tmp_path, pytestconfig):
    package_dir = pytestconfig.getoption("backend_package_dir")
    if package_dir is None:
        pytest.skip("Select the build to test with --backend-package-dir; no backend is chosen automatically.")
    root = Path(__file__).resolve().parents[1]
    backend_info = _run_backend(package_dir, [], cwd=tmp_path)
    assert backend_info.returncode == 0, backend_info.stdout + backend_info.stderr
    selected_backend = json.loads(backend_info.stdout)
    print(f"Native backend: {selected_backend['native']}")
    print(f"SHA-256: {selected_backend['sha256']}")

    config_path = root / "polyfem-data" / "units" / "neohookean.json"
    assert config_path.is_file(), f"Backend smoke config is missing: {config_path}. Initialize polyfem-data."
    expected_metrics, margin = _load_expected_error_metrics(config_path)

    output_dir = tmp_path / "backend_smoke"
    result = _run_backend(
        package_dir,
        [
            "solve",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--log-level",
            "2",
            "--max-threads",
            "1",
        ],
        cwd=tmp_path,
        expected_backend=selected_backend,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert output_dir.exists()
    assert any(output_dir.iterdir())

    actual_metrics = _load_actual_error_metrics(output_dir)
    for key, expected_value in expected_metrics.items():
        assert key in actual_metrics
        assert abs(actual_metrics[key] - expected_value) <= margin


def test_transient_linear_elasticity(tmp_path, pytestconfig):
    package_dir = pytestconfig.getoption("backend_package_dir")
    if package_dir is None:
        pytest.skip("Select the build to test with --backend-package-dir; no backend is chosen automatically.")

    # Run in a child so a native crash fails this test without terminating pytest.
    example = Path(__file__).resolve().parents[1] / "examples/quickstart/transient_elasticity.py"
    result = _run_backend(package_dir, [str(example)], cwd=tmp_path, action="""
import runpy
import numpy as np
solution = runpy.run_path(args[0])["main"]().sol
np.save("displacement.npy", solution)
""")
    assert result.returncode == 0, result.stdout + result.stderr

    # Four P1 triangles, fixed corners. Only the center's vertical DOF is loaded.
    # PolyFEM negates the assembled RHS, so the center load is -(-1) * area / 3.
    mass, load, dt = 1 / 6, 1 / 3, 0.01
    mu = 1000 / (2 * (1 + 0.3))
    lam = 1000 * 0.3 / (1 - 0.3**2)  # plane stress
    stiffness = 2 * (lam + 3 * mu)
    u = v = 0.0
    for _ in range(5):  # BDF1 from rest
        next_u = (mass * (u + dt * v) + dt**2 * load) / (mass + dt**2 * stiffness)
        v = (next_u - u) / dt
        u = next_u

    displacement = np.load(tmp_path / "displacement.npy").reshape(-1, 2)
    expected = np.zeros((5, 2))
    expected[-1, 1] = u
    np.testing.assert_allclose(displacement[displacement[:, 1].argsort()], expected, rtol=1e-10, atol=1e-14)
