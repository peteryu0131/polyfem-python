"""Local volume selections bind the same fields as bodies, using their own IDs."""

from typing import get_type_hints

import numpy as np
import pytest

import polyfem
import polyfempy


REGIONS = {
    "axis": {"axis": "-x", "position": 0.5, "relative": True},
    "box": {"box": [[0, 0], [0.5, 1]]},
    "sphere": {"center": [0, 0.5], "radius": 0.5},
    "cylinder": {"p1": [0, 0], "p2": [0, 1], "radius": 0.5},
    "plane": {"point": [0.5, 0], "normal": [-1, 0]},
}


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("shape", REGIONS)
def test_generated_volume_methods_bind_the_selected_id(strategy, shape):
    model = polyfem.model(id_strategy=strategy)
    beam = model.mesh(mesh="beam.obj")
    select = getattr(beam, "volume_" + shape)
    region = select(**REGIONS[shape])
    label = region.selection_ref.backend_id
    assert select.__module__ == "polyfempy.generated_api.handle_methods"
    assert get_type_hints(select)["return"] is type(region)
    assert label != beam.selection_ref.backend_id
    assert select(**REGIONS[shape]).selection_ref.backend_id == label
    if strategy == "counter":
        assert (beam.selection_ref.backend_id, label) == (1, 2)
    mat = polyfem.linear_elasticity(E=1000, nu=0.3)
    region.material(mat)
    region.rhs(value=[0, -1])
    region.velocity(value=[2, 0])
    region.solution(value=[0, 0])
    region.acceleration(value=[0, 3])
    region.discr_order(order=2)
    cfg = model.config().as_dict()
    assert cfg["geometry"][0]["volume_selection"] == [{"id": label, **REGIONS[shape]}]
    assert cfg["materials"] == [{**mat.as_dict(), "id": label}]
    assert cfg["boundary_conditions"]["rhs"] == [{"id": label, "value": [0, -1]}]
    assert cfg["initial_conditions"] == {
        "velocity": [{"id": label, "value": [2, 0]}],
        "solution": [{"id": label, "value": [0, 0]}],
        "acceleration": [{"id": label, "value": [0, 3]}],
    }
    assert cfg["space"]["discr_order"] == [{"id": label, "order": 2}]
    assert not hasattr(region, "dirichlet")
    assert not hasattr(model.mesh(mesh="wall.obj", is_obstacle=True), "volume_axis")


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("local_first", [False, True])
def test_whole_body_settings_cannot_erase_a_partial_selection(strategy, local_first):
    model = polyfem.model(id_strategy=strategy)
    beam = model.mesh(mesh="beam.obj")
    base = beam.selection_ref.backend_id

    def defaults():
        beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
        beam.rhs(value=[0, -1])
        beam.velocity(value=[1, 0])
        beam.solution(value=[0, 0.01])
        beam.acceleration(value=[0, 2])
        beam.discr_order(order=2)

    if not local_first:
        defaults()
    left = beam.volume_axis(**REGIONS["axis"])
    local = left.selection_ref.backend_id
    left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
    if local_first:
        defaults()
    beam.keep_volume_selection()
    cfg = model.config().as_dict()
    assert cfg["geometry"] == model.geometry()
    first, last = cfg["geometry"][0]["volume_selection"]
    assert first == {"id": local, **REGIONS["axis"]}
    assert last["id"] == base
    assert len(cfg["materials"]) == 2
    assert {m["id"]: m["E"] for m in cfg["materials"]} == {local: 2000, base: 1000}
    assert len(cfg["boundary_conditions"]["dirichlet_boundary"]) == 1
    for records in [cfg["boundary_conditions"]["rhs"], cfg["space"]["discr_order"],
                    *cfg["initial_conditions"].values()]:
        assert len(records) == 2
        assert records[0]["id"] == base and records[1] == {**records[0], "id": local}
    assert model.initial_conditions() == cfg["initial_conditions"]
    assert model.config().as_dict() == cfg
    with pytest.raises(ValueError, match="partial volumes"):
        model.mesh(mesh="other.obj", same_volume_as=beam)
    assert model.config().as_dict() == cfg


@pytest.mark.parametrize("setting", ["material", "rhs"])
def test_partial_selection_cannot_erase_a_whole_body_setting(setting):
    model = polyfem.model()
    beam = model.mesh(mesh="beam.obj")
    if setting == "rhs":
        beam.rhs(value=[0, -1])
    else:
        beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
    before = model.config().as_dict()
    part = beam.volume_axis(**REGIONS["axis"])
    cfg = model.config().as_dict()
    assert [r["id"] for r in cfg["geometry"][0]["volume_selection"]] == [2, 1]
    if setting == "rhs":
        assert before["boundary_conditions"]["rhs"] == [0, -1]
        assert cfg["boundary_conditions"]["rhs"] == [{"id": i, "value": [0, -1]} for i in (1, 2)]
        part.rhs(value=[0, 0])
        assert model.config().as_dict()["boundary_conditions"]["rhs"][1] == {"id": 2, "value": [0, 0]}
    else:
        assert before["geometry"][0]["volume_selection"] == 1
        assert cfg["materials"] == [before["materials"][0], {**before["materials"][0], "id": 2}]
    assert model.mesh(mesh="other.obj").selection_ref.backend_id == 3


@pytest.mark.parametrize("strategy", ["counter", "hash"])
def test_region_overrides_only_the_settings_it_supplies(strategy):
    model = polyfem.model(id_strategy=strategy)
    beam = model.mesh(mesh="beam.obj", volume_selection=41)
    beam.velocity(value=[1, 2])
    beam.discr_order(order=2)
    beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
    left = beam.volume_box(**REGIONS["box"], append=False)
    local = left.selection_ref.backend_id
    before = model.config()
    left.velocity(value=[0, 0])
    left.discr_order(order=1)
    cfg = model.config().as_dict()
    assert before.as_dict()["initial_conditions"]["velocity"][1]["value"] == [1, 2]
    assert cfg["initial_conditions"]["velocity"] == [{"id": 41, "value": [1, 2]}, {"id": local, "value": [0, 0]}]
    assert cfg["space"]["discr_order"] == [{"id": 41, "order": 2}, {"id": local, "order": 1}]
    assert cfg["materials"][1] == {**cfg["materials"][0], "id": local}
    assert [r["id"] for r in cfg["geometry"][0]["volume_selection"]] == [local, 41]


def test_inherited_records_respect_fe_space_and_explicit_ids():
    model = polyfem.model()
    beam = model.mesh(mesh="beam.obj", volume_selection=10)
    model.initial_conditions(solution=[{"id": 10, "value": [0, 1]}])
    beam.velocity(value=[1, 2])
    beam.discr_order(order=2)
    part = beam.volume_axis(**REGIONS["axis"], id=11)
    part.velocity(value=[0, 0], fe_space=3)
    part.discr_order(order=1, fe_space=3)
    cfg = model.config().as_dict()
    initial = cfg["initial_conditions"]
    assert initial["solution"] == [{"id": i, "value": [0, 1]} for i in (10, 11)]
    assert [r for r in initial["velocity"] if r["id"] == 11] == [
        {"id": 11, "value": [0, 0], "fe_space": 3}, {"id": 11, "value": [1, 2]},
    ]
    assert [r for r in cfg["space"]["discr_order"] if r["id"] == 11] == [
        {"id": 11, "order": 2}, {"id": 11, "order": 1, "fe_space": 3},
    ]


def test_each_missing_setting_inherits_from_its_own_body():
    model = polyfem.model(keep_volume_selections=True)
    first = model.mesh(mesh="a.obj")
    second = model.mesh(mesh="b.obj")
    first.material(polyfem.linear_elasticity(E=1000, nu=0.3))
    second.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    first.volume_axis(**REGIONS["axis"]).rhs(value=[0, 0])
    second.volume_axis(**REGIONS["axis"]).rhs(value=[0, -1])
    cfg = model.config().as_dict()
    assert {m["id"]: m["E"] for m in cfg["materials"]} == {1: 1000, 2: 2000, 3: 1000, 4: 2000}
    assert [[r["id"] for r in g["volume_selection"]] for g in cfg["geometry"]] == [[3, 1], [4, 2]]


@pytest.mark.parametrize("strategy", ["counter", "hash"])
def test_volume_helpers_use_the_existing_volume_id_pool(strategy):
    model = polyfem.model(id_strategy=strategy)
    beam = model.mesh(mesh="beam.obj")
    with pytest.raises(ValueError, match="automatically"):
        beam.volume_axis(**REGIONS["axis"], id=beam.selection_ref.backend_id)
    part = beam.volume_axis(**REGIONS["axis"])
    with pytest.raises(ValueError, match="automatically"):
        model.mesh(mesh="other.obj", volume_selection=part.selection_ref.backend_id)
    assert beam.volume_box(**REGIONS["box"], id=41).selection_ref.backend_id == 41
    assert beam.volume_box(**REGIONS["box"]).selection_ref.backend_id == 41
    assert model.mesh(mesh="tagged.obj", volume_selection=41).selection_ref.backend_id == 41
    if strategy == "counter":
        assert model.mesh(mesh="other.obj").selection_ref.backend_id == 42


@pytest.fixture
def beam_mesh(tmp_path, monkeypatch):
    if not polyfempy.cpp_backend_available():
        pytest.skip("C++ backend is unavailable")
    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "beam.obj"
    mesh.write_text("v 0 0 0\nv .5 0 0\nv 1 0 0\nv 0 1 0\nv .5 1 0\nv 1 1 0\n"
                    "f 1 2 5\nf 1 5 4\nf 2 3 6\nf 2 6 5\n")
    return str(mesh)


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("shape", REGIONS)
def test_native_explicit_volume_regions_match_manual_split(beam_mesh, shape, strategy):
    model = polyfem.model(id_strategy=strategy)
    model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"))
    beam = model.mesh(mesh=beam_mesh)
    beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
    left = getattr(beam, "volume_" + shape)(**REGIONS[shape])
    right = beam.volume_axis(axis="+x", position=0.5, relative=True)
    for part, stiffness, force in [(left, 2000, -2), (right, 1000, -1)]:
        part.material(polyfem.linear_elasticity(E=stiffness, nu=0.3))
        part.rhs(value=[0, force])
    cfg = model.config()
    manual = cfg.as_dict()
    manual["geometry"][0]["volume_selection"] = [
        {"id": 41, "axis": "-x", "position": 0.5}, {"id": 42, "axis": "+x", "position": 0.5},
    ]
    manual["materials"] = [
        {"id": 41, "type": "LinearElasticity", "E": 2000, "nu": 0.3},
        {"id": 42, "type": "LinearElasticity", "E": 1000, "nu": 0.3},
    ]
    manual["boundary_conditions"]["rhs"] = [{"id": 41, "value": [0, -2]}, {"id": 42, "value": [0, -1]}]
    expected = polyfempy.solve(cfg=manual).sol
    actual = polyfempy.solve(cfg=cfg).sol
    assert np.isfinite(expected).all() and np.abs(expected).max() > 1e-6
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("transient", [False, True])
def test_native_inherited_settings_match_explicit_regions(beam_mesh, strategy, transient):
    def run(inherit, change_material=True):
        model = polyfem.model(id_strategy=strategy)
        model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"), max_threads=1)
        material = polyfem.linear_elasticity
        if transient:
            model.time(dt=0.01, time_steps=3, integrator="BDF")
            material = polyfem.neo_hookean
        beam = model.mesh(mesh=beam_mesh)
        beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])

        def conditions(target):
            target.rhs(value=[0, -1])
            if transient:
                target.discr_order(order=2)
                target.solution(value=[0, 0.001])
                target.velocity(value=[0.1, 0])
                target.acceleration(value=[0, 1])

        if inherit:
            beam.material(material(E=1000, nu=0.3, rho=1))
            conditions(beam)
        left = beam.volume_axis(**REGIONS["axis"])
        if change_material or not inherit:
            left.material(material(E=2000 if change_material else 1000, nu=0.3, rho=1))
        if not inherit:
            right = beam.volume_axis(axis="+x", position=0.5, relative=True)
            right.material(material(E=1000, nu=0.3, rho=1))
            conditions(left)
            conditions(right)
        return polyfempy.solve(cfg=model.config()).sol

    expected = run(False)
    actual = run(True)
    assert np.isfinite(expected).all() and np.abs(expected).max() > 1e-6
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(actual - run(True, change_material=False))) > 1e-8


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("settings_first", [True, False])
def test_automatic_region_cannot_overwrite_a_stored_material(strategy, settings_first):
    model = polyfem.model(id_strategy=strategy)
    beam = model.mesh(mesh="tagged.msh")
    left = beam.volume_axis(**REGIONS["axis"])
    label = left.selection_ref.backend_id
    material = polyfem.linear_elasticity(E=1000, nu=0.3, id=[41, label])
    if settings_first:
        model.materials([material])
    left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    if not settings_first:
        model.materials([material])
    with pytest.raises(ValueError, match=f"volume ID {label}"):
        model.config()


def test_ambiguous_mesh_tags_require_explicit_load_scope():
    model = polyfem.model()
    model.materials([polyfem.linear_elasticity(id=42, E=1000, nu=0.3)])
    for i in range(2):
        beam = model.mesh(mesh="tagged.msh")
        beam.rhs(value=[0, -1 - i])
        beam.volume_axis(**REGIONS["axis"]).material(polyfem.linear_elasticity(E=2000, nu=0.3))
    with pytest.raises(ValueError, match="multiple meshes"):
        model.config()


def test_stored_tag_equal_to_automatic_body_id_keeps_its_force():
    model = polyfem.model()
    beam = model.mesh(mesh="tagged.msh")
    model.materials([polyfem.linear_elasticity(id=[1, 42], E=1000, nu=0.3)])
    beam.rhs(value=[0, -1])
    left = beam.volume_axis(**REGIONS["axis"])
    left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    cfg = model.config().as_dict()
    assert [r["id"] for r in cfg["geometry"][0]["volume_selection"]] == [2]
    assert {r["id"] for r in cfg["boundary_conditions"]["rhs"]} == {1, 2, 42}


@pytest.fixture
def tagged_mesh(tmp_path, monkeypatch):
    if not polyfempy.cpp_backend_available():
        pytest.skip("C++ backend is unavailable")
    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "tagged.msh"
    # Two adjacent unit squares with physical tags 41 and 42 in Gmsh 4.1.
    mesh.write_text(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$Entities\n0 0 2 0\n1 0 0 0 1 1 0 1 41 0\n2 1 0 0 2 1 0 1 42 0\n$EndEntities\n"
        "$Nodes\n1 6 1 6\n2 1 0 6\n1 2 3 4 5 6\n"
        "0 0 0\n1 0 0\n2 0 0\n0 1 0\n1 1 0\n2 1 0\n$EndNodes\n"
        "$Elements\n2 4 1 4\n2 1 2 2\n1 1 2 5\n2 1 5 4\n"
        "2 2 2 2\n3 2 3 6\n4 2 6 5\n$EndElements\n"
    )
    return str(mesh)


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("local_force", [None, [0, 0]])
def test_native_body_force_preserves_unselected_mesh_materials(tagged_mesh, strategy, local_force):
    model = polyfem.model(id_strategy=strategy)
    model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"), max_threads=1)
    beam = model.mesh(mesh=tagged_mesh)
    beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
    model.materials([polyfem.linear_elasticity(id=i, E=e, nu=0.3) for i, e in [(41, 1500), (42, 1000)]])
    beam.rhs(value=[0, -1])
    left = beam.volume_axis(**REGIONS["axis"])
    left.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    if local_force is not None:
        left.rhs(value=local_force)

    cfg = model.config()
    manual = cfg.as_dict()
    assert manual == model.config().as_dict()
    assert manual["geometry"][0].pop("volume_selection") == [{"id": left.selection_ref.backend_id, **REGIONS["axis"]}]
    manual["materials"] = [
        {"id": 41, "type": "LinearElasticity", "E": 2000, "nu": 0.3},
        {"id": 42, "type": "LinearElasticity", "E": 1000, "nu": 0.3},
    ]
    manual["boundary_conditions"]["rhs"] = [
        {"id": 41, "value": local_force if local_force is not None else [0, -1]},
        {"id": 42, "value": [0, -1]},
    ]
    expected = polyfempy.solve(cfg=manual).sol
    assert np.isfinite(expected).all() and np.abs(expected).max() > 1e-6
    np.testing.assert_allclose(polyfempy.solve(cfg=cfg).sol, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("rules, split", [
    ([("-x", 1.5, 2000), ("+x", 0.5, 3000)], 1.5),
    ([("+x", 0.5, 3000), ("-x", 1.5, 2000)], 0.5),
    ([("-x", 2 / 3, 2000), ("+x", 2 / 3, 3000)], 1.0),
    ([("-x", -10, 2000)], None),
])
def test_native_first_matching_region_wins(tagged_mesh, rules, split):
    def run(strategy):
        model = polyfem.model(id_strategy=strategy)
        model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"), max_threads=1)
        beam = model.mesh(mesh=tagged_mesh)
        beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
        beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
        beam.rhs(value=[0, -1])
        for axis, position, stiffness in rules:
            region = beam.volume_axis(axis=axis, position=position)
            region.material(polyfem.linear_elasticity(E=stiffness, nu=0.3))
        return model.config()

    cfg = run("counter")
    manual = cfg.as_dict()
    manual["boundary_conditions"]["rhs"] = [0, -1]
    if split is None:
        manual["geometry"][0]["volume_selection"] = 1
        manual["materials"] = [manual["materials"][0]]
    else:
        manual["geometry"][0]["volume_selection"] = [
            {"id": 51, "axis": "-x", "position": split}, {"id": 52, "axis": "+x", "position": split},
        ]
        manual["materials"] = [
            {"id": 51, "type": "LinearElasticity", "E": 2000, "nu": 0.3},
            {"id": 52, "type": "LinearElasticity", "E": 3000, "nu": 0.3},
        ]
    expected = polyfempy.solve(cfg=manual).sol
    assert np.isfinite(expected).all() and np.abs(expected).max() > 1e-6
    for actual in (cfg, run("hash")):
        np.testing.assert_allclose(polyfempy.solve(cfg=actual).sol, expected, rtol=1e-12, atol=1e-14)
