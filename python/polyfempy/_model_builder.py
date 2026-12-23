from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from .generated_api import handle_methods
from .generated_api.relationship_store import (
    MISSING as _MISSING, BindingHandle, RelationshipBuilder, SelectionHandle as SelectionHandle, WholeSelectionOwner,
    SelectionRef, set_payload_field, _bind_payload_from_call, _parse_list_item_consumer, _payload_dict, _Record, _snapshot,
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
        self._volume_defaults = {}
        self._rhs_only_owners = set()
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
        if volume_selection is not None or self._keep_volume_selections:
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
        if namespace == "volume" and type(label) is int:
            self._check_geometry_id(namespace, label)
        selection = super()._add_selection(
            owner_id, namespace, field, fields, append=append, id_field=id_field, class_path=class_path,
        )
        if namespace == "volume":
            ids = self._partial_volume_ids.setdefault(owner_id, [])
            assigned = selection.selection_ref.backend_id
            # Re-selecting a manually tagged region must leave its ID explicit.
            if assigned not in ids:
                ids.append(assigned)
                if label is None:
                    self._automatic_volume_ids.add(assigned)
        return selection

    def _write_selection_field(self, owner_id, field, payload, *, append):
        # An explicit whole-body ID still lives on the original mesh descriptor.
        # Keep it as the fallback and write the first region on the model record.
        if field == self._volume_field and owner_id in self._volume_defaults:
            mesh = self._records[owner_id]
            if type(_payload_dict(mesh).get(field)) is int:
                set_payload_field(mesh, field, [payload] if append else payload)
                return
        super()._write_selection_field(owner_id, field, payload, append=append)

    def _section_geometry(self):
        geometry = []
        for owner_id, mesh in self._records.items():
            item = _snapshot(mesh)
            if owner_id in self._volume_defaults:
                label = self._volume_defaults[owner_id]
                if owner_id in self._partial_volume_ids:
                    # C++ takes the first match. The last rule starts at the mesh's
                    # minimum x and covers every remaining cell in both 2D and 3D.
                    regions = item[self._volume_field]
                    if not isinstance(regions, list):
                        regions = [regions]
                    fallback = self._api.volume_selection_axis(id=label, axis="+x", position=0, relative=True)
                    item[self._volume_field] = [*regions, fallback.as_dict()]
                else:
                    item[self._volume_field] = label
            geometry.append(item)
        return geometry

    def merge_section(self, name, explicit=_MISSING):
        section = super().merge_section(name, explicit)
        if not self._partial_volume_ids or not self._volume_defaults:
            return section
        # The manifest supplies the ID paths for both body and region bindings.
        # Work on the exported records so a later local setting can replace a default.
        consumers = {r["consumer"] for r in self._relationships_by_api.values() if r["namespace"] == "volume"}
        for consumer in consumers:
            path, key = _parse_list_item_consumer(consumer)
            if path[0] != name:
                continue
            records = section
            for field in path[1:]:
                records = records.get(field) if isinstance(records, dict) else None
            if isinstance(records, list) and all(isinstance(r, dict) for r in records):
                self._inherit_volume_settings(records, key, path)
        return section

    def _inherit_volume_settings(self, records, key, path):
        by_id = {}
        for record in records:
            labels = record.get(key, [])
            for label in labels if isinstance(labels, list) else [labels]:
                by_id.setdefault(label, []).append(record)
        for owner, regions in self._partial_volume_ids.items():
            if owner not in self._volume_defaults:
                continue
            for default in by_id.get(self._volume_defaults[owner], ()):
                for label in regions:
                    local = by_id.get(label, ())
                    space = default.get("fe_space", -1)
                    if any(r.get("fe_space", -1) in (-1, space) for r in local):
                        continue
                    inherited = {**default, key: label}
                    # C++ takes the last matching order, but the first matching
                    # initial condition or load. Keep a space-specific override first in priority.
                    if local and space == -1 and path == ("space", "discr_order"):
                        records.insert(records.index(local[0]), inherited)
                    else:
                        records.append(inherited)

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
        # An automatic region and a stored material must not silently share
        # a label. The backend keeps only the last material for each ID.
        if self._partial_volume_ids and "materials" in self._config_sections:
            stored = self._referenced_ids({"materials": self._config_sections["materials"]}, namespace="volume")
            for binding in self._consumer_lists.get(("materials",), ()):
                if binding.label in stored and binding.label in self._automatic_volume_ids:
                    raise ValueError(
                        f"Automatic volume ID {binding.label} conflicts with a stored material. "
                        "Choose an unused explicit ID for the volume selection."
                    )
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

    def _preserve_tagged_volumes(self, values, loads):
        # C++ checks selection rules before the mesh's original tags. A fallback
        # added only for body.rhs would hide the tags used by stored materials.
        owners = self._rhs_only_owners.intersection(self._partial_volume_ids)
        if not owners or "materials" not in values:
            return
        tags = self._referenced_ids({"materials": values["materials"]}, namespace="volume")
        for regions in self._partial_volume_ids.values():
            tags.difference_update(regions)
        if tags.issubset(self._volume_defaults.values()):
            return

        # Material IDs alone cannot tell us which mesh owns a tag.
        geometry = values["geometry"]
        if sum(not item.get("is_obstacle") for item in geometry) != 1:
            raise ValueError(
                "Cannot assign body.rhs to mesh material IDs across multiple meshes. "
                "Use model.rhs for a uniform load or set explicit volume selections."
            )
        owner, = owners
        base = self._volume_defaults[owner]
        mesh = next(item for item in geometry if not item.get("is_obstacle"))
        mesh[self._volume_field].pop()  # Remove only the generated fallback.
        # A stored tag can have the same number as the automatic body ID.
        # Keep it in the load list along with all other non-local material IDs.
        for index, entry in enumerate(loads):
            if entry["id"] == base:
                loads[index:index + 1] = [{**entry, "id": tag} for tag in sorted(tags)]
                break

    def _export_body_rhs(self, values, defaulted):
        if not self._consumer_lists.get(("boundary_conditions", "rhs")):
            return
        loads = values["boundary_conditions"]["rhs"]
        if "geometry" in defaulted:
            self._preserve_tagged_volumes(values, loads)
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
        if "geometry" in defaulted and self._rhs_only_owners:
            # Only omit tags introduced for the RHS itself. Raw config sections
            # can also refer to these IDs without going through a body handle.
            referenced_ids = shared_ids | self._referenced_ids(values, namespace="volume", exclude={"body.rhs"})
            for owner_id, item in zip(self._records, geometry):
                if owner_id in self._rhs_only_owners and item[self._volume_field] not in referenced_ids:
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
            raise ValueError("same_volume_as requires a single volume, but this body has partial volumes.")
        return ref

    def _binding_applied(self, api, target):
        if target is not self:
            return
        if api == "body.rhs":
            if self.owner_id not in self._model._volume_defaults:
                self._model._volume_defaults[self.owner_id] = self.selection_ref.backend_id
                self._model._rhs_only_owners.add(self.owner_id)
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
        self._model._volume_defaults[self.owner_id] = self._require_mesh().backend_id
        self._model._rhs_only_owners.discard(self.owner_id)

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
