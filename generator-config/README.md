# PolyFEM generator configuration

The API generator reads these project settings during generation.

- `builder.json` selects the PolyFEM builder, its extra helpers and the spec paths to exclude.
- `api_aliases.json` defines public names, field aliases and configuration shortcuts.
- `id_relationships.json` connects geometry IDs to materials and physical conditions. It also says which selections share an ID counter.

The generic generator lives in the `python-from-jse/` submodule.

## Generated global configuration helpers

The generic generator accepts keyword arguments directly on polymorphic
factories, for example `polyfem.time(dt=0.01, tend=0.5, integrator="BDF")`.
It selects a schema branch using its required fields; explicit variant objects
remain supported for compatibility.

Root configuration sections also generate methods on the model builder:

```python
import polyfem

model = polyfem.model()
model.time(dt=0.01, tend=0.5, integrator="BDF")
model.units(length="cm", mass="g", time="s")
model.output(directory="runs/example")
config = model.config()
```

These setters return the model and replace the same section when called again.
Passing that section again to `model.config(...)` raises an error instead of
silently overriding it. Shared builder methods also support setting `space`,
`materials`, and `initial_conditions`, while preserving their no-argument reads.
`boundary_conditions(...)` saves keyword settings but keeps its dictionary return
value for existing callers. Passing that unchanged dictionary to `model.config(...)`
is supported without duplicating boundary entries.

Explicit section settings are combined with body settings when exporting the
model. Lists are appended; conflicting non-list fields raise an error. Repeating
a setter replaces only its explicit settings. ID assignment remains in the
shared builder and relationship rules, so users can work with body and selection
objects. See [Model settings](../API.md#model-settings) for examples and merge rules.

The generator creates methods from the input spec. PolyFEM implements mesh,
obstacle and RHS behavior in `python/polyfempy/_model_builder.py`. A removed
field referenced by a configured shortcut or relationship fails validation
before the generated files are replaced. Regenerate from the repository root.

```powershell
python tools/generate_polyfem_api.py
```

## Geometry and ID binding

Geometry factories also generate model methods such as `model.mesh(...)`,
`model.mesh_array(...)` and `model.mesh_sequence(...)`. Use
`is_obstacle=True` to mark an obstacle.

Shared builder logic registers geometry and binds IDs. Body-level consumers
such as `body.material(...)` use volume relationships. Direct boundary
conditions such as `body.dirichlet(...)` use the configured surface
relationships and select the whole boundary. Partial selections retain their
own handles.

Selection helper names and fields come from the spec and the relationships.
For example, the surface relationships identify `geometry[*].surface_selection`
and its ID, and the selection spec defines the `axis` variant and its arguments.
Together they generate `surface_axis(...)`. Adding a named selection variant
with that ID generates its helper on the next run.

Read [id_relationships.json](id_relationships.json) by selection type.
Each `producer` names the geometry field where the ID comes from. Each entry
in `methods` maps a Python method to the JSON field that receives the ID.

- `volume` uses `"api": ["body", "volume"]`. The six methods use the same
  mapping on a whole body and on a selected region. For example, calling
  `left.material(steel)` on a region created with `beam.volume_axis(...)`
  writes that region's ID to `materials[*].id`. The spec supplies the shapes.
- `surface` has `"whole_selection": true` to enable `surface_all()`. Two meshes
  can use the same ID with `second.surface_all(same_as=first_surface)`.
- `point` reuses the surface methods through `same_methods_as`. It keeps its
  own producer. Add a supported boundary condition once under `surface.methods`
  to generate it for both surfaces and points.
- `curve` reserves IDs already present in the geometry. It has no methods yet.

`"shared_id_counters": [["surface", "point"]]` makes the first surface and
the next point get different automatic IDs, e.g. 1 and 2. Volumes count
separately from 1. Sharing methods alone does not link the counters.
The same groups apply to optional hash IDs. `builder.hash_id_max` in
`builder.json` caps them at 2147483646, the maximum integer ID in the
Dirichlet condition spec. PolyFEM reserves the next value for unselected
boundaries. The default counter is unchanged.
Run `python tools/generate_polyfem_api.py` from the repo root after edits.
The generator still reads the earlier list and `relationships` formats.

The builder can customize a root section through a private `_section_<name>`
method. That method is exposed only when the section exists in the spec.
`builder.source_root` points to the package source relative to `builder.json`,
so the generator can read the adapter's declared methods and retain their type
signatures without importing the package during generation.
A collection handler such as `_item_geometry` receives the generated item
factory name. The spec supplies the collection and its variants.

See [API.md](../API.md) for user-facing examples. New geometry types use the
same generated dispatch. New relationships must be described in
`id_relationships.json` and tested against the backend configuration.
