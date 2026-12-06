from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from .generated_api import handle_methods
from .generated_api.relationship_store import (
    MISSING as _MISSING, BindingHandle, RelationshipBuilder, SelectionHandle as SelectionHandle, SelectionOwner,
    SelectionRef, set_payload_field, _bind_payload_from_call, _payload_dict, _Record, _snapshot,
)

# At runtime the builder assembles these method groups from each model's rules.
if TYPE_CHECKING:
    from .generated_api.handle_methods import BodyHandleMethods, GeometryHandleMethods, ObstacleHandleMethods
else:
    BodyHandleMethods = GeometryHandleMethods = ObstacleHandleMethods = object


class ModelBuilder(RelationshipBuilder):
    def __init__(self, api_module, *, keep_volume_selections: bool = False, **rules):
        super().__init__(
            api_module, methods=handle_methods, handle_bases=(BodyHandle, GeometryHandle, ObstacleHandle), **rules,
        )
        self._body_type, self._geometry_type, self._obstacle_type = self._handle_types
        self._keep_volume_selections = keep_volume_selections
        self._automatic_volume_ids = set()
        self._rhs_only_volume_ids = {}
        self._implicit_surface_meshes = set()
        self._rhs = _MISSING

    def body(self):
        return self._body_type(self)

    def rhs(self, value):
        if self._consumer_lists.get(("boundary_conditions", "rhs")):
            raise TypeError("Use either model.rhs(...) or body.rhs(...), not both")
        if self._rhs is not _MISSING:
            raise TypeError("rhs already configured on this model")
        self._rhs = value
        return self

    def _register_body_mesh(self, payload):
        values = _payload_dict(payload)
        same_volume_as = values.pop("same_volume_as", None)

        def body_mesh(**fields):
            fields.pop("same_volume_as", None)
            if handle_methods.geometry_return_kind("mesh", fields) != "BodyHandle":
                raise ValueError("body.mesh requires a deformable mesh with a single volume group")
            return self._api.mesh(**fields)

        record = _Record(payload, body_mesh)
        body = self._add_geometry("mesh", values, same_volume_as, record=record)
        assert isinstance(body, BodyHandle)
        return body.owner_id, body.volume_ref

    def _item_geometry(self, factory_name, /, *, same_volume_as=None, **kwargs):
        return self._add_geometry(factory_name, kwargs, same_volume_as)

    def _add_geometry(self, factory_name, values, same_volume_as, *, record=None):
        if same_volume_as is not None:
            if not isinstance(same_volume_as, BodyHandle) or same_volume_as._model is not self:
                raise ValueError("same_volume_as requires a body from this model")
            if "volume_selection" in values or values.get("is_obstacle"):
                raise ValueError("Specify one volume group on a deformable geometry")
            values["volume_selection"] = same_volume_as._require_mesh().backend_id
            if record is not None:
                set_payload_field(record, "volume_selection", values["volume_selection"])

        if record is None:
            record = _Record(getattr(self._api, factory_name)(**values))
        owner_id = self._register_record(
            "geometry[*]", record,
            validate_id=self._check_geometry_id if same_volume_as is None else None,
        )
        if same_volume_as is not None:
            same_volume_as.keep_volume_selection()
        kind = handle_methods.geometry_return_kind(factory_name, values)
        if kind is None:
            return None
        if kind == "ObstacleHandle":
            return self._obstacle_type(self, record)
        if kind == "SelectionHandle":
            ref = self._allocate_selection("surface", backend_id=values["surface_selection"])
            return self._selection_handle(ref)
        if kind == "GeometryHandle":
            return self._geometry_type(self, owner_id)
        if kind != "BodyHandle":
            raise ValueError(f"Unsupported geometry handle: {kind}")
        volume_selection = values.get("volume_selection")
        volume_ref = self._allocate_selection(
            "volume", backend_id=volume_selection, mesh_uuid=owner_id,
        )
        body = self._body_type(self, owner_id, volume_ref)
        if volume_selection is None:
            self._automatic_volume_ids.add(volume_ref.backend_id)
            if self._keep_volume_selections:
                body.keep_volume_selection()
        return body

    def _check_geometry_id(self, namespace, label):
        if namespace == "volume" and label in self._automatic_volume_ids:
            raise ValueError(
                f"volume ID {label} is already assigned automatically to another body. "
                "Choose a different ID or use same_volume_as to share its volume."
            )

    def _section_geometry(self):
        geometry = []
        for owner_id, mesh in self._records.items():
            item = _snapshot(mesh)
            if owner_id in self._rhs_only_volume_ids:
                item["volume_selection"] = self._rhs_only_volume_ids[owner_id]
            geometry.append(item)
        return geometry

    def _section_boundary_conditions(self, **kwargs):
        """Save keyword settings and keep the legacy dictionary return value."""
        if kwargs:
            self._set_consumer_section("boundary_conditions", kwargs)
        return cast(dict, self._model_section("boundary_conditions"))

    def _validate_section(self, name, explicit):
        if (name == "boundary_conditions" and isinstance(explicit, dict)
                and "rhs" in explicit and self._consumer_lists.get((name, "rhs"))):
            raise TypeError("Use either body.rhs(...) or explicit rhs, not both")

    def config(self, **kwargs):
        # Older callers pass the dictionary returned by boundary_conditions().
        if (
            "boundary_conditions" in self._config_sections
            and kwargs.get("boundary_conditions") is not None
        ):
            if _payload_dict(kwargs["boundary_conditions"]) == self._section_boundary_conditions():
                kwargs.pop("boundary_conditions")
        values = self._config_values(kwargs, skip={"boundary_conditions"})
        rhs = values.pop("rhs", _MISSING)
        if self._rhs is not _MISSING:
            if rhs is not _MISSING:
                raise TypeError(
                    "Use either model.rhs(...) or config(rhs=...), not both"
                )
            rhs = self._rhs

        use_model_geometry = "geometry" not in values
        if use_model_geometry:
            values["geometry"] = self._section_geometry()

        explicit_boundary = values.pop("boundary_conditions", _MISSING)
        if explicit_boundary is _MISSING or explicit_boundary is None:
            boundary_kwargs = {}
        else:
            boundary_kwargs = _payload_dict(explicit_boundary)

        if rhs is not _MISSING:
            if "rhs" in boundary_kwargs:
                raise TypeError(
                    "Use either rhs=... or boundary_conditions with rhs, not both"
            )
            boundary_kwargs["rhs"] = rhs

        boundary_conditions = self._model_section("boundary_conditions", boundary_kwargs)
        if (
            boundary_conditions
            or explicit_boundary is not _MISSING
            or rhs is not _MISSING
        ):
            values["boundary_conditions"] = boundary_conditions

        if self._consumer_lists.get(("boundary_conditions", "rhs")):
            self._export_body_rhs(values, use_model_geometry)
        return self._api.config(**values)

    def _export_body_rhs(self, values, use_model_geometry):
        loads = values["boundary_conditions"]["rhs"]
        vector = None
        for entry in loads:
            value = entry.get("value")
            if entry.keys() != {"id", "value"} or not isinstance(value, (list, tuple)):
                return
            if not value or not all(type(component) in (int, float) for component in value):
                return
            if vector is None:
                vector = list(value)
            elif list(value) != vector:
                return

        geometry = values["geometry"]
        if not isinstance(geometry, (tuple, list)):
            return
        volume_ids = set()
        shared_ids = set()
        for mesh in geometry:
            item = _payload_dict(mesh)
            if item.get("is_obstacle"):
                continue
            volume_id = item.get("volume_selection")
            if type(volume_id) is not int or volume_id <= 0:
                return
            if volume_id in volume_ids:
                shared_ids.add(volume_id)
            volume_ids.add(volume_id)
        if volume_ids != {entry["id"] for entry in loads}:
            return

        values["boundary_conditions"]["rhs"] = vector
        if use_model_geometry and self._rhs_only_volume_ids:
            # Only omit tags introduced for the RHS itself. Raw config sections
            # can also refer to these IDs without going through a body handle.
            referenced_ids = shared_ids | self._referenced_ids(values, namespace="volume", exclude={"body.rhs"})
            for owner_id, item in zip(self._records, geometry):
                if owner_id in self._rhs_only_volume_ids and item["volume_selection"] not in referenced_ids:
                    del item["volume_selection"]

    def _whole_surface(self, owner_id):
        if owner_id is None:
            raise ValueError("body.mesh(...) must be called before configuring a boundary")
        current = _payload_dict(self._records[owner_id]).get("surface_selection")
        if current is not None and not isinstance(current, int):
            raise ValueError(
                "This mesh already has a partial or file-based surface selection. "
                "Apply the boundary condition to the selected surface."
            )
        return self._label_record(
            self._records[owner_id], "surface_selection", "surface",
            label=current if current is not None and current > 0 else None, owner_id=owner_id,
        )

    def _write_selection_field(self, owner_id, field, payload, *, append):
        if (
            field == "surface_selection"
            and owner_id in self._implicit_surface_meshes
            and (append or not isinstance(payload, int))
        ):
            raise ValueError(
                "A whole-boundary condition is already bound to this mesh. "
                "Choose the partial surface before applying its boundary condition."
            )
        super()._write_selection_field(owner_id, field, payload, append=append)

    def _validate_binding(self, consumer_path, id_field, payload):
        if consumer_path == ("boundary_conditions", "rhs"):
            if self._rhs is not _MISSING:
                raise TypeError("Use either model.rhs(...) or body.rhs(...), not both")
            if any(item.label == payload[id_field] for item in self._consumer_lists.get(consumer_path, ())):
                raise TypeError("rhs already configured for this body ID")


class _MeshSelections(SelectionOwner):
    def _binding_target(self, api):
        return self._model._whole_surface(self.owner_id)

    def _binding_applied(self, api, target):
        self._model._implicit_surface_meshes.add(self.owner_id)


class GeometryHandle(_MeshSelections, GeometryHandleMethods):
    pass


class BodyHandle(_MeshSelections, BodyHandleMethods):
    def __init__(self, model, owner_id=None, volume_ref: SelectionRef | None = None):
        super().__init__(model, owner_id)
        self.volume_ref = volume_ref

    def mesh(self, *args, **kwargs):
        if self.owner_id is not None:
            raise ValueError("body.mesh(...) was already configured")
        payload = _bind_payload_from_call("body.mesh", args, kwargs)
        owner_id, volume_ref = self._model._register_body_mesh(payload)
        self.owner_id = owner_id
        self.volume_ref = volume_ref
        return self

    @property
    def selection_ref(self):
        return self._require_mesh()

    def _binding_target(self, api):
        if self._model._relationship_for(api)["namespace"] == "surface":
            return super()._binding_target(api)
        return self

    def _binding_applied(self, api, target):
        if target is not self:
            return super()._binding_applied(api, target)
        if api == "body.rhs":
            mesh = self._model._records[self.owner_id]
            if "volume_selection" not in _payload_dict(mesh):
                self._model._rhs_only_volume_ids[self.owner_id] = self.selection_ref.backend_id
        else:
            self.keep_volume_selection()

    def surface_from_file(self, file, *, tag=None):
        """Use a PolyFEM sideset. A tag is optional for a single group."""
        self._require_mesh()
        with Path(file).open(encoding="utf-8") as rows:
            tags = {int(row.split()[0]) for row in rows if row.strip()}
        if tag is None:
            if len(tags) != 1:
                raise ValueError("Specify a tag for a sideset with multiple boundary groups")
            tag = next(iter(tags))
        if tag not in tags or tag <= 0:
            raise ValueError("Expected a positive tag from the sideset")
        geometry = self._model._records[self.owner_id]
        current = _payload_dict(geometry).get("surface_selection")
        payload = {"file": str(file)}
        if current != payload:
            selection = self._model._api.surface_selection_file(**payload)
            self._model._write_selection_field(self.owner_id, "surface_selection", selection, append=False)
        for boundary_tag in tags:
            if boundary_tag > 0:
                self._model._selection_pool.reserve("surface", boundary_tag)
        ref = self._model._allocate_selection("surface", backend_id=tag, mesh_uuid=self.owner_id)
        return self._model._selection_handle(ref)

    def keep_volume_selection(self) -> None:
        """Write this body's assigned volume ID to its geometry on export."""
        volume_ref = self._require_mesh()
        geometry = self._model._records[self.owner_id]
        set_payload_field(geometry, "volume_selection", volume_ref.backend_id)
        self._model._rhs_only_volume_ids.pop(self.owner_id, None)

    def _require_mesh(self) -> SelectionRef:
        if self.owner_id is None or self.volume_ref is None:
            raise ValueError("body.mesh(...) must be called before configuring body")
        return self.volume_ref

    def _selection_owner(self):
        self._require_mesh()
        return self.owner_id


class ObstacleHandle(BindingHandle, ObstacleHandleMethods):
    def __init__(self, model, geometry):
        self._model = model
        self._geometry = geometry
        self._surface = None

    def surface_all(self):
        if self._surface is None:
            self._surface = self._model._label_record(self._geometry, "surface_selection", "surface")
        return self._surface

    def _binding_target(self, api):
        return self.surface_all()
