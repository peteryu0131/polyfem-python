"""Optional hash IDs on the same public handles as the sequential builder."""

import pytest

import polyfem as pf


def label(handle):
    return handle.selection_ref.backend_id


def test_repeated_mesh_keys_are_stable_and_local_to_the_builder():
    def build(order):
        model = pf.model(id_strategy="hash")
        ids = {}
        for key in order:
            body = model.mesh(mesh="a.obj", key=key)
            side = body.surface_axis(axis="-x", position=0)
            side.dirichlet(value=[0, 0])
            ids[key] = label(body), label(side)
        assert all("key" not in g for g in model.config().as_dict()["geometry"])
        return ids

    ids = build(["left", "right"])
    assert ids == build(["right", "left"])
    assert all(1 <= n <= 2147483646 for pair in ids.values() for n in pair)
    assert ids["left"][0] != ids["right"][0]
    assert ids["left"][1] != ids["right"][1]
    assert ids["left"][0] != 1


def test_hash_unnamed_mesh_instances_and_explicit_sharing():
    model = pf.model(id_strategy="hash")
    first = model.mesh(mesh="a.obj")
    second = model.mesh(mesh="a.obj")
    shared = model.mesh(mesh="a.obj", same_volume_as=first)
    assert label(first) != label(second)
    assert label(shared) == label(first)
    surface = first.surface_all()
    assert label(second.surface_all(same_as=surface)) == label(surface)
    assert label(first.dirichlet(value=[0, 0])) == label(surface)
    assert label(pf.model(id_strategy="hash").mesh(mesh="a.obj")) == label(first)
    assert label(pf.model().mesh(mesh="a.obj")) == 1


def test_hash_selection_keeps_original_binding_across_live_edits():
    model = pf.model(id_strategy="hash")
    body = model.mesh(mesh="a.obj")
    box = [[0, 0], [1, 1]]
    selection = body.point_box(box=box)
    selection.dirichlet(value=[0, 0])
    before = model.config()
    box[1][0] = 2
    assert label(body.point_box(box=[[0, 0], [2, 1]])) == label(selection)
    assert label(body.point_box(box=[[0, 0], [1, 1]])) != label(selection)
    for cfg, end in ((before, 1), (model.config(), 2)):
        data = cfg.as_dict()
        point = data["geometry"][0]["point_selection"][0]
        assert point["box"][1][0] == end
        assert point["id"] == label(selection) == data["boundary_conditions"]["dirichlet_boundary"][0]["id"]


def test_hash_reserved_ids_and_late_conflicts():
    def fresh():
        return pf.model(id_strategy="hash")

    original = fresh().mesh(mesh="part.obj")
    taken = label(original.surface_axis(axis="x", position=1))
    model = fresh()
    model.mesh(mesh="manual.obj", volume_selection=label(original),
               point_selection=[{"id": taken, "axis": "x", "position": 1}])
    body = model.mesh(mesh="part.obj")
    side = body.surface_axis(axis="x", position=1)
    assert label(body) != label(original)
    assert label(side) != taken
    before = model.config().as_dict()
    with pytest.raises(ValueError, match="automatically"):
        model.mesh(mesh="late.obj", volume_selection=label(body))
    with pytest.raises(ValueError, match="automatically"):
        body.point_axis(axis="x", position=0, id=label(side))
    with pytest.raises(ValueError, match="automatically"):
        model.mesh(mesh="late.obj", surface_selection=label(side))
    assert model.config().as_dict() == before


def test_hash_keys_on_descriptors_and_duplicate_errors():
    model = pf.model(id_strategy="hash")
    body = model.body().mesh(pf.mesh(mesh="a.obj"), key="beam")
    assert label(body) == label(pf.model(id_strategy="hash").mesh(mesh="b.obj", key="beam"))
    before = model.config().as_dict()
    with pytest.raises(ValueError, match="key"):
        model.mesh(mesh="other.obj", key="beam")
    assert model.config().as_dict() == before
    with pytest.raises(ValueError, match="id_strategy"):
        pf.model(id_strategy="typo")


def test_hash_instances_use_initial_geometry_and_keep_explicit_ids():
    def build(order):
        m = pf.model(id_strategy="hash")
        handles = {}
        for x in order:
            handles[x] = m.mesh(mesh="a.obj", transformation={"translation": [x, 0]})
        return {x: label(body) for x, body in handles.items()}

    ids = build([0, 2])
    assert ids == build([2, 0]) and ids[0] != ids[2]
    m = pf.model(id_strategy="hash")
    body = m.mesh(mesh="a.obj", volume_selection=41)
    assert label(body) == 41
    assert label(body.surface_all(id=41)) == 41
    with pytest.raises(ValueError, match="2147483646"):
        m.mesh(mesh="part.obj", surface_selection=2147483647)
    assert label(m.mesh(mesh="a.obj", volume_selection=41)) == 41


def test_hash_file_tags_share_reservations_with_points(tmp_path):
    def point(body):
        return body.point_axis(axis="x", position=1)

    taken = label(point(pf.model(id_strategy="hash").mesh(mesh="part.obj")))
    sideset = tmp_path / "tags.txt"
    sideset.write_text(f"41 0\n{taken} 1\n", encoding="utf-8")
    model = pf.model(id_strategy="hash")
    first = model.mesh(mesh="wall.obj")
    assert label(first.surface_from_file(sideset, tag=41)) == 41
    assert label(point(model.mesh(mesh="part.obj"))) != taken
    model = pf.model(id_strategy="hash")
    point(model.mesh(mesh="part.obj"))
    other = model.mesh(mesh="wall.obj")
    before = model.config().as_dict()
    with pytest.raises(ValueError, match="automatically"):
        other.surface_from_file(sideset, tag=41)
    assert model.config().as_dict() == before


def test_hash_ids_for_whole_surfaces_do_not_depend_on_binding_order():
    def build(reverse):
        m = pf.model(id_strategy="hash")
        wall = m.mesh(mesh="wall.obj", is_obstacle=True)
        body = m.mesh(mesh="part.obj")
        owners = [wall, body] if reverse else [body, wall]
        for obj in owners:
            obj.dirichlet(value=[0, 0])
        return label(body.surface_all()), label(wall.surface_all())

    assert build(False) == build(True)


def test_hash_mode_preserves_tags_until_a_volume_binding_needs_them():
    m = pf.model(id_strategy="hash")
    m.mesh(mesh="tagged.msh")
    assert "volume_selection" not in m.config().as_dict()["geometry"][0]
    m.mesh(mesh="offset.msh", volume_selection={"id_offset": 1000})
    assert m.config().as_dict()["geometry"][1]["volume_selection"] == {"id_offset": 1000}
