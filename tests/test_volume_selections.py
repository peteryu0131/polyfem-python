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


def test_whole_body_settings_cannot_erase_a_partial_selection():
    model = polyfem.model()
    beam = model.mesh(mesh="beam.obj")
    beam.volume_axis(**REGIONS["axis"]).material(polyfem.linear_elasticity(E=1000, nu=0.3))
    beam.surface_axis(axis="-x", position=0).dirichlet(value=[0, 0])
    before = model.config().as_dict()
    with pytest.raises(ValueError, match="partial volumes"):
        beam.material(polyfem.linear_elasticity(E=2000, nu=0.3))
    with pytest.raises(ValueError, match="partial volumes"):
        beam.rhs(value=[0, -1])
    with pytest.raises(ValueError, match="partial volumes"):
        beam.keep_volume_selection()
    with pytest.raises(ValueError, match="partial volumes"):
        model.mesh(mesh="other.obj", same_volume_as=beam)
    assert model.config().as_dict() == before


@pytest.mark.parametrize("setting", ["material", "rhs"])
def test_partial_selection_cannot_erase_a_whole_body_setting(setting):
    model = polyfem.model()
    beam = model.mesh(mesh="beam.obj")
    if setting == "rhs":
        beam.rhs(value=[0, -1])
    else:
        beam.material(polyfem.linear_elasticity(E=1000, nu=0.3))
    before = model.config().as_dict()
    with pytest.raises(ValueError, match="whole selection|partial volumes"):
        beam.volume_axis(**REGIONS["axis"])
    assert model.config().as_dict() == before
    assert model.mesh(mesh="other.obj").selection_ref.backend_id == 2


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


@pytest.mark.parametrize("strategy", ["counter", "hash"])
@pytest.mark.parametrize("shape", REGIONS)
def test_native_explicit_volume_regions_match_manual_split(tmp_path, monkeypatch, shape, strategy):
    if not polyfempy.cpp_backend_available():
        pytest.skip("C++ backend is unavailable")
    monkeypatch.chdir(tmp_path)
    mesh = tmp_path / "beam.obj"
    mesh.write_text("v 0 0 0\nv .5 0 0\nv 1 0 0\nv 0 1 0\nv .5 1 0\nv 1 1 0\n"
                    "f 1 2 5\nf 1 5 4\nf 2 3 6\nf 2 6 5\n")
    model = polyfem.model(id_strategy=strategy)
    model.solver(linear=polyfem.linear(solver="Eigen::SimplicialLDLT"))
    beam = model.mesh(mesh=str(mesh))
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
