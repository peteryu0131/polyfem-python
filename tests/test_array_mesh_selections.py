"""Keep model selections attached when solve receives an array mesh."""

import copy
import json

import numpy as np
import pytest

import polyfem
from polyfempy import solve
from polyfempy.runtime import _solve_backend as backend


VERTICES = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], dtype=float)
CELLS = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])


class RecordingSolver:
    def __init__(self):
        self.calls = []

    def set_settings(self, settings, strict_validation):
        assert strict_validation is True
        self.settings = json.loads(settings)
        self.calls.append("settings")

    def set_mesh(self, vertices, cells):
        self.calls.append("raw arrays")

    def set_settings_with_mesh(self, settings, vertices, cells):
        self.set_settings(settings, strict_validation=True)
        self.calls.append("configured arrays")
        np.testing.assert_array_equal(vertices, VERTICES)
        np.testing.assert_array_equal(cells, CELLS)
        assert cells.dtype == np.int32

    def load_mesh_from_settings(self):
        self.calls.append("file")

    def solve(self, log_level):
        self.calls.append("solve")
        return {"_result_bundle": True, "sol": np.zeros((10, 1))}


@pytest.mark.parametrize("config_kind", ["model", "dict", "file"])
@pytest.mark.parametrize("whole_boundary", [False, True])
def test_solve_preserves_automatic_material_and_boundary_links(
    monkeypatch, tmp_path, config_kind, whole_boundary,
):
    model = polyfem.model()
    body = model.mesh(mesh="array.msh")
    body.material(polyfem.neo_hookean(E=1000, nu=0.3))
    if whole_boundary:
        body.dirichlet(value=[0, 0])
    else:
        body.surface_axis(axis="-x", position=0, relative=True).dirichlet(value=[0, 0])
        body.surface_axis(axis="x", position=1, relative=True).neumann(value=[1, 0])
    body.rhs(value=[0, -1])
    config = model.config()
    original = config.as_dict()
    if config_kind == "dict":
        config = copy.deepcopy(original)
    elif config_kind == "file":
        config = tmp_path / "simulation.json"
        config.write_text(json.dumps(original), encoding="utf-8")
    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)

    solve(VERTICES, CELLS, cfg=config)

    assert solver.calls == ["settings", "configured arrays", "solve"]
    geometry = solver.settings["geometry"][0]
    assert geometry == original["geometry"][0]
    assert solver.settings["materials"][0]["id"] == geometry["volume_selection"]
    conditions = solver.settings["boundary_conditions"]
    assert conditions["rhs"] == [0, -1]
    selection = geometry["surface_selection"]
    if whole_boundary:
        assert conditions["dirichlet_boundary"][0]["id"] == selection
    else:
        assert conditions["dirichlet_boundary"][0]["id"] == selection[0]["id"]
        assert conditions["neumann_boundary"][0]["id"] == selection[1]["id"]
        assert selection[0]["id"] != selection[1]["id"]
    assert model.config().as_dict() == original
    if config_kind == "dict":
        assert config == original


@pytest.mark.parametrize("tagged", [False, True])
def test_array_material_respects_global_or_body_scope(monkeypatch, tagged):
    material = {"type": "LinearElasticity", "E": 1000, "nu": 0.3}
    if tagged:
        material["id"] = 7
    config = {"geometry": {"mesh": "unused.obj", "volume_selection": 7}, "materials": material}
    original = copy.deepcopy(config)
    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)

    solve(VERTICES, CELLS, cfg=config)

    assert solver.settings["materials"] == ([material] if tagged else material)
    assert config == original


def test_array_mesh_keeps_obstacles_and_skips_disabled_bodies(monkeypatch):
    config = {
        "geometry": [
            {"mesh": "unused.obj", "enabled": False},
            {"mesh": "array.msh", "surface_selection": 4},
            {"type": "ground", "height": -1, "is_obstacle": True},
        ],
        "materials": {"type": "NeoHookean", "E": 1000, "nu": 0.3},
    }
    original = copy.deepcopy(config)
    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)

    solve(VERTICES, CELLS, cfg=config)

    assert solver.calls == ["settings", "configured arrays", "solve"]
    assert solver.settings["geometry"] == original["geometry"]
    assert config == original


@pytest.mark.parametrize("geometry,message", [
    ([{"mesh": "first.obj"}, {"mesh": "second.obj"}], "exactly one"),
    ([{"mesh": "unused.obj", "enabled": False}], "exactly one"),
    ([{"type": "ground", "height": 0, "is_obstacle": True}], "exactly one"),
    ([{"type": "mesh_array", "mesh": "part.obj", "array": {}}], "type 'mesh'"),
])
def test_ambiguous_array_geometry_fails_before_loading_settings(monkeypatch, geometry, message):
    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)

    with pytest.raises(ValueError, match=message):
        solve(VERTICES, CELLS, cfg={"geometry": geometry})

    assert solver.calls == []


@pytest.mark.parametrize("field,default,explicit,message", [
    ("enabled", False, True, "exactly one"),
    ("is_obstacle", True, False, "exactly one"),
    ("type", "plane", "mesh", "type 'mesh'"),
])
def test_array_geometry_reads_generated_defaults_before_loading(monkeypatch, field, default, explicit, message):
    from polyfempy.generated_api.generated_class import RUNTIME_DEFAULTS

    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)
    monkeypatch.setitem(RUNTIME_DEFAULTS, f"/geometry/*/{field}", default)
    geometry = {"mesh": "part.obj"}
    with pytest.raises(ValueError, match=message):
        solve(VERTICES, CELLS, cfg={"geometry": geometry})
    assert solver.calls == []

    geometry[field] = explicit
    solve(VERTICES, CELLS, cfg={"geometry": geometry})
    assert solver.calls == ["settings", "configured arrays", "solve"]
    assert solver.settings["geometry"] == geometry


def test_old_backend_reports_missing_array_selection_support(monkeypatch):
    class OldSolver:
        def set_settings(self, *args, **kwargs):
            pytest.fail("An incompatible backend must fail before settings are applied")

    monkeypatch.setattr(backend, "build_solver", OldSolver)
    with pytest.raises(RuntimeError, match="cannot apply geometry selections.*array meshes"):
        solve(VERTICES, CELLS, cfg={"geometry": {"mesh": "array.msh"}})


def test_arrays_without_geometry_keep_the_existing_backend_path(monkeypatch):
    class OldSolver(RecordingSolver):
        def __getattribute__(self, name):
            if name == "set_settings_with_mesh":
                raise AttributeError(name)
            return super().__getattribute__(name)

    solver = OldSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)
    solve(VERTICES, CELLS, cfg={"materials": {"type": "NeoHookean", "E": 1000, "nu": 0.3}})
    assert solver.calls == ["settings", "raw arrays", "solve"]


def test_file_mesh_still_uses_the_file_loader(monkeypatch):
    solver = RecordingSolver()
    monkeypatch.setattr(backend, "build_solver", lambda: solver)
    solve(cfg={"geometry": {"mesh": "part.msh"}})
    assert solver.calls == ["settings", "file", "solve"]


def _write_square_mesh(mesh):
    mesh.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv .5 .5 0\n"
        "f 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("source", ["file", "array", "array_with_geometry"])
def test_native_solver_public_methods(tmp_path, monkeypatch, source):
    import polyfempy

    if not polyfempy.cpp_backend_available():
        pytest.skip("Solver integration requires the native backend")
    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "square.obj"
    settings = json.dumps({
        "geometry": [{"mesh": str(mesh)}],
        "materials": {"type": "LinearElasticity", "E": 1000, "nu": 0.3},
        "boundary_conditions": {"rhs": [0, -1], "dirichlet_boundary": [{"id": "all", "value": [0, 0]}]},
        "solver": {"linear": {"solver": "Eigen::SimplicialLDLT"}},
    })
    solver = polyfempy.Solver()
    if source == "array_with_geometry":
        solver.set_settings_with_mesh(json=settings, vertices=VERTICES, connectivity=CELLS)
    else:
        solver.set_settings(json=settings, strict_validation=True)
        if source == "file":
            _write_square_mesh(mesh)
            solver.load_mesh_from_settings()
        else:
            solver.set_mesh(vertices=VERTICES, connectivity=CELLS)

    solver.set_max_threads(nthreads=1)
    solver.set_log_level(log_level=6)
    assert json.loads(solver.settings())["solver"]["linear"]["solver"] == "Eigen::SimplicialLDLT"
    bundle = solver.solve(log_level=6)
    assert bundle["_result_bundle"] is True
    assert bundle["meta"] == {"from_bundle": True, "solution": "raw_backend_solution"}
    assert np.isfinite(bundle["sol"]).all()
    assert np.max(np.abs(bundle["sol"])) > 1e-6


@pytest.mark.parametrize("field,default", [("enabled", False), ("is_obstacle", True), ("type", "plane")])
def test_native_array_geometry_reads_generated_defaults(monkeypatch, field, default):
    import polyfempy
    from polyfempy.generated_api.generated_class import RUNTIME_DEFAULTS

    if not polyfempy.cpp_backend_available():
        pytest.skip("Checking native geometry defaults requires a native build")

    monkeypatch.setitem(RUNTIME_DEFAULTS, f"/geometry/*/{field}", default)
    settings = json.dumps({
        "geometry": [{"mesh": "part.obj"}],
        "materials": {"type": "LinearElasticity", "E": 1000, "nu": 0.3},
    })
    with pytest.raises(ValueError, match="one enabled deformable mesh"):
        polyfempy.Solver().set_settings_with_mesh(settings, VERTICES, CELLS)


def test_native_hash_ids_preserve_two_instances_with_different_materials(tmp_path, monkeypatch):
    import polyfempy

    if not polyfempy.cpp_backend_available():
        pytest.skip("C++ backend is unavailable")
    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "square.obj"
    _write_square_mesh(mesh)

    def run(strategy, order):
        model = polyfem.model(id_strategy=strategy)
        model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"))
        for i in order:
            options = {"key": ("left", "right")[i]} if strategy == "hash" else {}
            body = model.mesh(mesh=str(mesh), transformation={"translation": [2 * i, 0]}, **options)
            body.material(polyfem.linear_elasticity(E=1000 * (i + 1), nu=0.3))
            body.surface_axis(axis="-x", position=0, relative=True).dirichlet(value=[0, 0])
            body.rhs(value=[0, -1])
        return solve(cfg=model.config()).sol

    for order in ((0, 1), (1, 0)):
        expected = run("counter", order)
        assert np.isfinite(expected).all() and abs(expected).max() > 1e-6
        np.testing.assert_allclose(run("hash", order), expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("whole_boundary,global_material", [(False, False), (True, False), (True, True)])
def test_native_array_selections_match_a_file_solve(tmp_path, monkeypatch, whole_boundary, global_material):
    import polyfempy

    if not polyfempy.cpp_backend_available():
        pytest.skip("C++ backend is unavailable; array selection integration requires a native build")

    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "square.obj"
    _write_square_mesh(mesh)
    model = polyfem.model()
    if global_material:
        body = model.mesh(mesh=str(mesh), volume_selection=7)
    else:
        body = model.mesh(mesh=str(mesh))
        body.material(polyfem.neo_hookean(E=1000, nu=0.3))
    if whole_boundary:
        body.dirichlet(value=[0, 0])
    else:
        body.surface_axis(axis="-x", position=0, relative=True).dirichlet(value=[0, 0])
    model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"))
    body.rhs(value=[0, -1])
    config = model.config()
    if global_material:
        config = config.as_dict()
        config["materials"] = {"type": "LinearElasticity", "E": 1000, "nu": 0.3}

    file_result = solve(cfg=config)
    # The array path must not open the configured FEM file.
    mesh.unlink()
    array_result = solve(VERTICES, CELLS, cfg=config)

    assert np.isfinite(array_result.sol).all()
    assert abs(array_result.sol).max() > 1e-6
    # File decoding can change the numbering of the same finite-element nodes.
    np.testing.assert_allclose(
        np.sort(array_result.sol.ravel()), np.sort(file_result.sol.ravel()), rtol=1e-6, atol=1e-9,
    )
