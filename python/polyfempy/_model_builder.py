from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from .generated_api import handle_methods
from .generated_api.relationship_store import (
    MISSING as _MISSING, BindingHandle, RelationshipBuilder, SelectionHandle as SelectionHandle, WholeSelectionOwner,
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
        self._volume_field = self._producer_field("geometry[*]", "volume")
        self._keep_volume_selections = keep_volume_selections
        self._automatic_volume_ids = set()
        self._partial_volume_ids = {}
        self._rhs_only_volume_ids = {}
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

    def _item_geometry(self, factory_name, /, *, same_volume_as=None, key=None, **kwargs):
        return self._add_geometry(factory_name, kwargs, same_volume_as, key=key)

    def _add_geometry(self, factory_name, values, same_volume_as, *, record=None, key=None):
        if same_volume_as is not None:
            if not isinstance(same_volume_as, BodyHandle) or same_volume_as._model is not self:
                raise ValueError("same_volume_as requires a body from this model")
            if self._volume_field in values or values.get("is_obstacle"):
                raise ValueError("Specify one volume group on a deformable geometry")
            values[self._volume_field] = same_volume_as._whole_volume().backend_id
            if record is not None:
                set_payload_field(record, self._volume_field, values[self._volume_field])

        if record is None:
            record = _Record(getattr(self._api, factory_name)(**values))
        owner_id = self._register_record(
            "geometry[*]", record, key=key,
            shared_namespace="volume" if same_volume_as is not None else None,
            validate_id=self._check_geometry_id if same_volume_as is None else None,
        )
        if same_volume_as is not None:
            same_volume_as.keep_volume_selection()
        return handle_methods.make_geometry_handle(self, factory_name, values, owner_id, record)

    def _surface_from_geometry(self, fields):
        ref = self._allocate_selection("surface", backend_id=fields[self._surface_field])
        return self._selection_handle(ref)

    def _body_from_geometry(self, owner_id, fields):
        volume_selection = fields.get(self._volume_field)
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
                f"volume ID {label} is already assigned automatically. "
                "Choose a different ID or use same_volume_as to share a whole volume."
            )

    def _add_selection(self, owner_id, namespace, field, fields, *, append, id_field="id", class_path=None):
        label = fields.get(id_field)
        if namespace == "volume":
            # A body-only RHS may not have written the whole-volume ID yet.
            if owner_id in self._rhs_only_volume_ids:
                raise ValueError("Cannot mix body.rhs with partial volumes. Set rhs on each volume.")
            if type(label) is int:
                self._check_geometry_id(namespace, label)
        selection = super()._add_selection(
            owner_id, namespace, field, fields, append=append, id_field=id_field, class_path=class_path,
        )
        if namespace == "volume":
            ids = self._partial_volume_ids.setdefault(owner_id, set())
            assigned = selection.selection_ref.backend_id
            # Re-selecting a manually tagged region must leave its ID explicit.
            if label is None and assigned not in ids:
                self._automatic_volume_ids.add(assigned)
            ids.add(assigned)
        return selection

    def _section_geometry(self):
        geometry = []
        for owner_id, mesh in self._records.items():
            item = _snapshot(mesh)
            if owner_id in self._rhs_only_volume_ids:
                item[self._volume_field] = self._rhs_only_volume_ids[owner_id]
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
        boundary = kwargs.get("boundary_conditions")
        if ("boundary_conditions" in self._config_sections and boundary is not None
                and _payload_dict(boundary) == self._section_boundary_conditions()):
            del kwargs["boundary_conditions"]
        return self._assemble_config(
            kwargs,
            defaults={"geometry": self._section_geometry},
            object_sections={"boundary_conditions": self._add_global_rhs},
            finalize=self._export_body_rhs,
        )

    def _add_global_rhs(self, values, boundary):
        rhs = values.pop("rhs", _MISSING)
        if self._rhs is not _MISSING:
            if rhs is not _MISSING:
                raise TypeError(
                    "Use either model.rhs(...) or config(rhs=...), not both"
                )
            rhs = self._rhs

        if rhs is not _MISSING:
            if "rhs" in boundary:
                raise TypeError(
                    "Use either rhs=... or boundary_conditions with rhs, not both"
            )
            boundary["rhs"] = rhs

    def _export_body_rhs(self, values, defaulted):
        if not self._consumer_lists.get(("boundary_conditions", "rhs")):
            return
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
            volume_id = item.get(self._volume_field)
            if type(volume_id) is not int or volume_id <= 0:
                return
            if volume_id in volume_ids:
                shared_ids.add(volume_id)
            volume_ids.add(volume_id)
        if volume_ids != {entry["id"] for entry in loads}:
            return

        values["boundary_conditions"]["rhs"] = vector
        if "geometry" in defaulted and self._rhs_only_volume_ids:
            # Only omit tags introduced for the RHS itself. Raw config sections
            # can also refer to these IDs without going through a body handle.
            referenced_ids = shared_ids | self._referenced_ids(values, namespace="volume", exclude={"body.rhs"})
            for owner_id, item in zip(self._records, geometry):
                if owner_id in self._rhs_only_volume_ids and item[self._volume_field] not in referenced_ids:
                    del item[self._volume_field]

    @property
    def _surface_field(self):
        return self._whole_selection_field("surface") or self._producer_field("geometry[*]", "surface")

    def _validate_binding(self, consumer_path, id_field, payload):
        if consumer_path == ("boundary_conditions", "rhs"):
            if self._rhs is not _MISSING:
                raise TypeError("Use either model.rhs(...) or body.rhs(...), not both")
            if any(item.label == payload[id_field] for item in self._consumer_lists.get(consumer_path, ())):
                raise TypeError("rhs already configured for this body ID")


class GeometryHandle(WholeSelectionOwner, GeometryHandleMethods):
    pass


class BodyHandle(WholeSelectionOwner, BodyHandleMethods):
    def __init__(self, model, owner_id=None, volume_ref: SelectionRef | None = None):
        super().__init__(model, owner_id)
        self.volume_ref = volume_ref

    def mesh(self, *args, **kwargs):
        if self.owner_id is not None:
            raise ValueError("body.mesh(...) was already configured")
        key = kwargs.pop("key", None)
        payload = _bind_payload_from_call("body.mesh", args, kwargs)
        values = _payload_dict(payload)
        same_volume_as = values.pop("same_volume_as", None)
        model = self._model

        def body_mesh(**fields):
            fields.pop("same_volume_as", None)
            if handle_methods.geometry_return_kind("mesh", fields) != "BodyHandle":
                raise ValueError("body.mesh requires a deformable mesh with a single volume group")
            return model._api.mesh(**fields)

        record = _Record(payload, body_mesh)
        body = model._add_geometry("mesh", values, same_volume_as, record=record, key=key)
        assert isinstance(body, BodyHandle)
        self.owner_id = body.owner_id
        self.volume_ref = body.volume_ref
        return self

    @property
    def selection_ref(self):
        return self._require_mesh()

    def _whole_volume(self):
        ref = self._require_mesh()
        if self.owner_id in self._model._partial_volume_ids:
            raise ValueError("This body has partial volumes. Bind settings to each volume directly.")
        return ref

    def _binding_target(self, api):
        if self._model._relationship_for(api)["namespace"] == "volume":
            self._whole_volume()
        return super()._binding_target(api)

    def _binding_applied(self, api, target):
        if target is not self:
            return
        if api == "body.rhs":
            mesh = self._model._records[self.owner_id]
            if self._model._volume_field not in _payload_dict(mesh):
                self._model._rhs_only_volume_ids[self.owner_id] = self.selection_ref.backend_id
        else:
            self.keep_volume_selection()

    def surface_from_file(self, file, *, tag=None):
        """Use a PolyFEM sideset. A tag is optional for a single group."""
        self._require_mesh()
        with Path(file).open(encoding="utf-8") as rows:
            tags = {int(row.split()[0]) for row in rows if row.strip()}
        return self._model._select_existing_tag(
            self.owner_id, "surface", self._model._surface_field, tags, tag=tag,
            factory=self._model._api.surface_selection_file, fields={"file": str(file)},
        )

    def keep_volume_selection(self) -> None:
        """Write this body's assigned volume ID to its geometry on export."""
        volume_ref = self._whole_volume()
        geometry = self._model._records[self.owner_id]
        set_payload_field(geometry, self._model._volume_field, volume_ref.backend_id)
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
            self._surface = self._model._label_record(self._geometry, self._model._surface_field, "surface")
        return self._surface

    def _binding_target(self, api):
        return self.surface_all()
