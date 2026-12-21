"""Model settings must survive export without changing existing config calls."""

from functools import partial

import pytest

import polyfem
from polyfempy._model_builder import BodyHandle


@pytest.mark.parametrize(
    "section, fields",
    [
        ("space", {"discr_order": 2}),
        ("initial_conditions", {"velocity": [{"id": 7, "value": [1, 0]}]}),
        ("boundary_conditions", {"rhs": [0, -1]}),
        ("time", {"dt": 0.01, "tend": 0.1}),
        ("output", {"directory": "results"}),
    ],
)
def test_model_settings_match_explicit_config(section, fields):
    model = polyfem.model()
    returned = getattr(model, section)(**fields)
    if section == "boundary_conditions":
        assert isinstance(returned, dict)
    else:
        assert returned is model
    expected = polyfem.model().config(**{section: getattr(polyfem, section)(**fields)})
    assert model.config().as_dict() == expected.as_dict()
    assert model.config().as_dict() == expected.as_dict()


@pytest.mark.parametrize("as_list", [False, True])
def test_material_setting_accepts_one_material_or_a_list(as_list):
    material = polyfem.neo_hookean(E=1000, nu=0.3)
    value = [material] if as_list else material
    model = polyfem.model()
    assert model.materials(value) is model
    assert model.config().as_dict() == polyfem.model().config(materials=value).as_dict()


@pytest.mark.parametrize("factory", [polyfem.neo_hookean, polyfem.linear_elasticity])
def test_lame_parameters_survive_body_binding_and_config_round_trip(factory):
    model = polyfem.model()
    body = model.mesh(mesh="part.msh", volume_selection=7)
    material = factory(lambda_=10.0, mu=5.0)
    body.material(material)
    payload = model.config().as_dict()
    assert payload["materials"] == [
        {"type": material.as_dict()["type"], "lambda": 10.0, "mu": 5.0, "id": 7}
    ]
    assert polyfem.config(**payload).as_dict() == payload


@pytest.mark.parametrize("settings_first", [False, True])
def test_global_fields_and_body_lists_survive_in_either_order(settings_first):
    model = polyfem.model()
    body = model.mesh(mesh="part.msh", volume_selection=7)
    assert isinstance(body, BodyHandle)

    def settings():
        model.space(discr_orderq=4)
        model.initial_conditions(velocity=[{"id": 8, "value": [1, 0]}])
        model.materials(polyfem.neo_hookean(id=8, E=2000, nu=0.3))
        model.boundary_conditions(rhs=[0, -1])

    if settings_first:
        settings()
    body.discr_order(order=2)
    body.velocity(value=[0, 0])
    body.material(polyfem.neo_hookean(E=1000, nu=0.3))
    body.dirichlet(value=[0, 0])
    if not settings_first:
        settings()

    config = model.config().as_dict()
    assert config["space"] == {"discr_orderq": 4, "discr_order": [{"id": 7, "order": 2}]}
    assert [entry["id"] for entry in config["materials"]] == [8, 7]
    assert [entry["id"] for entry in config["initial_conditions"]["velocity"]] == [8, 7]
    assert config["boundary_conditions"]["rhs"] == [0, -1]
    assert len(config["boundary_conditions"]["dirichlet_boundary"]) == 1
    for section in ("space", "materials", "initial_conditions", "boundary_conditions"):
        assert getattr(model, section)() == config[section]


def test_replacing_settings_preserves_body_values_without_duplicates():
    model = polyfem.model()
    body = model.mesh(mesh="part.msh", volume_selection=7)
    assert isinstance(body, BodyHandle)
    body.velocity(value=[0, 0])
    body.dirichlet(value=[0, 0])
    model.initial_conditions(velocity=[{"id": 8, "value": [1, 0]}])
    model.initial_conditions(velocity=[{"id": 9, "value": [2, 0]}])
    model.space(discr_order=1)
    model.space(discr_order=2)
    model.boundary_conditions(rhs=[0, -1])
    model.boundary_conditions(rhs=[0, -2])
    first = model.config().as_dict()
    assert first == model.config().as_dict()
    assert first["space"] == {"discr_order": 2}
    assert [entry["id"] for entry in first["initial_conditions"]["velocity"]] == [9, 7]
    assert first["boundary_conditions"]["rhs"] == [0, -2]
    assert len(first["boundary_conditions"]["dirichlet_boundary"]) == 1


def test_boundary_dictionary_can_still_be_passed_to_config():
    model = polyfem.model()
    model.mesh(mesh="part.msh").dirichlet(value=[0, 0])
    boundary = model.boundary_conditions(rhs=[0, -1])
    assert isinstance(boundary, dict)
    expected = model.config().as_dict()
    assert model.config(boundary_conditions=boundary).as_dict() == expected
    assert len(expected["boundary_conditions"]["dirichlet_boundary"]) == 1


def test_explicit_boundary_list_and_body_conditions_are_merged_once():
    model = polyfem.model()
    model.mesh(mesh="part.msh").dirichlet(value=[0, 0])
    boundary = model.boundary_conditions(
        dirichlet_boundary=[{"id": 9, "value": [1, 0]}],
    )
    assert len(boundary["dirichlet_boundary"]) == 2
    assert model.config(boundary_conditions=boundary).as_dict()["boundary_conditions"] == boundary
    assert model.config().as_dict()["boundary_conditions"] == boundary


def test_body_and_selection_ids_stay_automatic_with_model_settings():
    model = polyfem.model()
    body = model.mesh(mesh="part.msh")
    body.material(polyfem.neo_hookean(E=1000, nu=0.3))
    body.velocity(value=[0, 0])
    body.surface_axis(axis="-x", position=0.0, relative=True).dirichlet(value=[0, 0])
    model.space(discr_order=2)
    model.boundary_conditions(rhs=[0, -1])
    config = model.config().as_dict()
    geometry = config["geometry"][0]
    assert config["materials"][0]["id"] == geometry["volume_selection"]
    assert config["initial_conditions"]["velocity"][0]["id"] == geometry["volume_selection"]
    assert config["boundary_conditions"]["dirichlet_boundary"][0]["id"] == geometry["surface_selection"][0]["id"]


@pytest.mark.parametrize("section", ["space", "materials", "initial_conditions", "boundary_conditions"])
def test_conflicting_config_argument_is_not_silently_ignored(section):
    model = polyfem.model()
    if section == "materials":
        model.materials(polyfem.neo_hookean(E=1000, nu=0.3))
    elif section == "space":
        model.space(discr_order=2)
    elif section == "initial_conditions":
        model.initial_conditions(velocity=[{"id": 7, "value": [0, 0]}])
    else:
        model.boundary_conditions(rhs=[0, -1])
    with pytest.raises(TypeError, match="already set"):
        model.config(**{section: {}})


@pytest.mark.parametrize("settings_first", [False, True])
@pytest.mark.parametrize("section", ["space", "boundary_conditions"])
def test_global_and_body_values_cannot_replace_each_other(section, settings_first):
    model = polyfem.model()
    body = model.mesh(mesh="part.msh")
    fields = {"discr_order": 2} if section == "space" else {"rhs": [0, -1]}
    if settings_first:
        getattr(model, section)(**fields)
    if section == "space":
        body.discr_order(order=1)
    else:
        body.rhs(value=[0, -2])
    if settings_first:
        with pytest.raises((TypeError, ValueError)):
            model.config()
    else:
        before = model.config().as_dict()
        with pytest.raises((TypeError, ValueError)):
            getattr(model, section)(**fields)
        assert model.config().as_dict() == before


def test_mutable_settings_stay_live_but_reading_and_exporting_take_snapshots():
    model = polyfem.model()
    fields = {"velocity": [{"id": 7, "value": [1, 0]}]}
    model.initial_conditions(**fields)
    previous = model.config()
    fields["velocity"][0]["value"][0] = 99
    snapshot = model.initial_conditions()
    assert isinstance(snapshot, dict)
    snapshot["velocity"][0]["value"][0] = 88
    assert previous.as_dict()["initial_conditions"]["velocity"][0]["value"] == [1, 0]
    assert model.config().as_dict()["initial_conditions"]["velocity"][0]["value"] == [99, 0]


def test_explicit_config_is_still_a_one_time_override():
    model = polyfem.model()
    body = model.mesh(mesh="part.msh")
    body.discr_order(order=1)
    before = model.config().as_dict()
    assert model.config(space=polyfem.space(discr_order=2)).as_dict()["space"] == {"discr_order": 2}
    assert model.config().as_dict() == before
    model.config(rhs=[0, -1])
    assert model.config().as_dict() == before


def test_two_beams_share_a_material_until_config_takes_a_snapshot():
    model = polyfem.model()
    beam = model.mesh(mesh="beam-a.msh")
    another_beam = model.mesh(mesh="beam-b.msh")
    material = polyfem.linear_elasticity(E=1000, nu=0.3)
    beam.material(material)
    another_beam.material(material)

    before = model.config()
    material.E = 2000
    after = model.config()
    assert material.as_dict() == {"type": "LinearElasticity", "E": 2000, "nu": 0.3}
    for cfg, young in ((before, 1000), (after, 2000)):
        payload = cfg.as_dict()
        assert [mesh["volume_selection"] for mesh in payload["geometry"]] == [1, 2]
        assert [(m["id"], m["E"]) for m in payload["materials"]] == [(1, young), (2, young)]


def test_mesh_descriptor_and_selections_keep_their_inputs_and_local_ids():
    model = polyfem.model()
    translation = [0, 0]
    mesh = polyfem.mesh(mesh="beam.obj", transformation={"translation": translation})
    beam = model.body().mesh(mesh)
    box = [[0, 0], [1, 1]]
    left = beam.point_box(box=box)
    boundary = {"value": [0, 0]}
    left.dirichlet(boundary)
    before = model.config()

    translation[0] = 4
    box[1][0] = 2
    boundary["value"] = [1, 0]
    same = beam.point_box(box=[[0, 0], [2, 1]])
    assert same.selection_ref.backend_id == left.selection_ref.backend_id
    assert beam.point_box(box=[[0, 0], [1, 1]]).selection_ref.backend_id != left.selection_ref.backend_id
    for cfg, x, edge, value in ((before, 0, 1, [0, 0]), (model.config(), 4, 2, [1, 0])):
        data = cfg.as_dict()
        geometry = data["geometry"][0]
        assert geometry["transformation"]["translation"][0] == x
        assert geometry["point_selection"][0]["box"][1][0] == edge
        assert data["boundary_conditions"]["dirichlet_boundary"] == [
            {"id": left.selection_ref.backend_id, "value": value}
        ]
    assert "point_selection" not in mesh.as_dict()


def test_solver_and_plain_containers_are_live_until_each_export():
    model = polyfem.model()
    solvers = ["Eigen::PardisoLDLT"]
    linear = polyfem.linear(solver=solvers)
    section = polyfem.solver(linear=linear)
    model.solver(linear=linear)
    material = {"type": "LinearElasticity", "E": 1000, "nu": 0.3}
    materials = [material]
    model.materials(materials)
    rhs = [0, -1]
    model.rhs(rhs)

    before = model.config()
    direct = polyfem.config(solver=section)
    solvers.append("Eigen::SimplicialLDLT")
    material["E"] = 2000
    materials.append({"type": "NeoHookean", "E": 3000, "nu": 0.35})
    rhs[1] = -2
    current = model.config().as_dict()
    assert current["solver"]["linear"]["solver"] == solvers
    assert [m["E"] for m in current["materials"]] == [2000, 3000]
    assert current["boundary_conditions"]["rhs"] == [0, -2]
    assert before.as_dict()["materials"][0]["E"] == 1000
    assert before.as_dict()["boundary_conditions"]["rhs"] == [0, -1]
    for old in (before, direct):
        assert old.as_dict()["solver"]["linear"]["solver"] == ["Eigen::PardisoLDLT"]


def test_registered_mesh_rejects_changes_that_would_invalidate_a_body_handle():
    model = polyfem.model()
    descriptor = {"mesh": "beam.obj", "volume_selection": 7}
    model.body().mesh(descriptor).material(polyfem.linear_elasticity(E=1000, nu=0.3))
    before = model.config()
    descriptor["volume_selection"] = 9
    with pytest.raises(ValueError, match="Selection IDs"):
        model.config()
    descriptor["volume_selection"] = 7
    descriptor["is_obstacle"] = True
    with pytest.raises(ValueError, match="deformable mesh"):
        model.config()
    del descriptor["is_obstacle"]
    assert model.config().as_dict() == before.as_dict()


@pytest.mark.parametrize("via_factory", [False, True], ids=["model.config", "polyfem.config"])
def test_config_rejects_duplicate_global_rhs(via_factory):
    model = polyfem.model()
    export = partial(polyfem.config, model=model) if via_factory else model.config
    boundary = {"rhs": [1, 0]}

    with pytest.raises(TypeError, match="rhs"):
        export(rhs=[0, -1], boundary_conditions=boundary)

    model.rhs([0, -1])
    with pytest.raises(TypeError, match="rhs"):
        export(rhs=[1, 0])
    with pytest.raises(TypeError, match="rhs"):
        export(boundary_conditions=boundary)
    with pytest.raises(TypeError, match="rhs"):
        export(boundary_conditions=polyfem.boundary_conditions(**boundary))


def test_uniform_body_rhs_tracks_the_current_deformable_geometry():
    model = polyfem.model()
    first = model.mesh(mesh="first.msh")
    first.rhs(value=[0, -1])
    model.mesh(mesh="wall.obj", is_obstacle=True)
    single = model.config().as_dict()
    assert single["boundary_conditions"]["rhs"] == [0, -1]
    assert "volume_selection" not in single["geometry"][0]

    second = model.mesh_array(mesh="second.msh", array=polyfem.array(size=[2, 1], offset=1))
    partial = model.config().as_dict()
    first_id = partial["geometry"][0]["volume_selection"]
    assert partial["boundary_conditions"]["rhs"] == [{"id": first_id, "value": [0, -1]}]
    assert "volume_selection" not in partial["geometry"][2]

    second.rhs(value=(0, -1))
    uniform = model.config().as_dict()
    assert uniform["boundary_conditions"]["rhs"] == [0, -1]
    assert all("volume_selection" not in mesh for mesh in uniform["geometry"])
    assert model.config().as_dict() == uniform


def test_uniform_body_rhs_keeps_ids_needed_by_other_settings():
    model = polyfem.model()
    first = model.mesh(mesh="first.msh", volume_selection=7)
    assert isinstance(first, BodyHandle)
    second = model.mesh(mesh="second.msh")
    third = model.mesh(mesh="third.msh")
    for body in (first, second, third):
        body.rhs(value=[0, -1])
    material = polyfem.neo_hookean(E=1000, nu=0.3)
    second.material(material)
    assert third.volume_ref is not None
    third_id = third.volume_ref.backend_id
    cfg = model.config(initial_conditions=polyfem.initial_conditions(
        velocity=[{"id": third_id, "value": [1, 0]}]
    )).as_dict()
    assert cfg["boundary_conditions"]["rhs"] == [0, -1]
    assert [g["volume_selection"] for g in cfg["geometry"]] == [7, cfg["materials"][0]["id"], third_id]
    assert "volume_selection" not in model.config().as_dict()["geometry"][2]


def test_body_rhs_preserves_shared_volumes_and_fe_space():
    model = polyfem.model()
    first = model.mesh(mesh="first.msh")
    first.rhs(value=[0, -1])
    model.mesh(mesh="second.msh", same_volume_as=first)
    cfg = model.config().as_dict()
    assert cfg["boundary_conditions"]["rhs"] == [0, -1]
    assert cfg["geometry"][0]["volume_selection"] == cfg["geometry"][1]["volume_selection"]

    model = polyfem.model()
    model.mesh(mesh="solid.msh").rhs(value=[0, -1], fe_space=1)
    cfg = model.config().as_dict()
    volume_id = cfg["geometry"][0]["volume_selection"]
    assert cfg["boundary_conditions"]["rhs"] == [{"id": volume_id, "value": [0, -1], "fe_space": 1}]


def test_rejected_body_rhs_keeps_existing_global_rhs_and_mesh_tags():
    model = polyfem.model()
    beam = model.mesh(mesh="beam.msh")
    model.rhs([0, -1])
    before = model.config().as_dict()
    with pytest.raises(TypeError, match="rhs"):
        beam.rhs(value=[1, 0])
    assert model.config().as_dict() == before
