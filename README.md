# PolyFEM-Python

Install the `polyfempy` distribution and use the public Python imports:

```python
import polyfem
import polyfem.diff as diff

model = polyfem.model()
```

See the [differentiable examples](examples/differentiable_example/README.md) for complete material and shape examples.

The current work-in-progress public API direction is:

- generated Python configuration helpers from `polyfem/json-specs/`
- PolyFEM-specific generator config under `generator-config/`
- `polyfempy.runtime.solve(...)` as the forward solve entry point
- generated/model-builder examples from the `examples/` submodule
- `solve(cfg=...)` accepts generated config objects, backend-shaped dicts, or JSON paths

The repository is being split into the Python package plus fixed submodule
checkouts for upstream source, generator, data, and examples:

- `polyfempy/runtime/`: handwritten solve/runtime layer.
- `polyfempy/generated_api/`: packaged generated config authoring API.
- `src/`: C++ extension sources.
- `polyfem/`: `polyfem/polyfem` submodule for PolyFEM backend source and
  canonical JSON specs.
- `python-from-jse/`: `polyfem/python-from-jse` submodule for the generic
  JSON-spec-to-Python generator and dummy examples.
- `generator-config/`: PolyFEM-specific generator config.
- `polyfem-data/`: `polyfem/polyfem-data` submodule for data, meshes, source
  JSON examples, and expected test data.
- `differentiability-data/`: optional `polyfem/differentiability-data`
  submodule for differentiable API examples and gradient regression fixtures.
- `examples/`: `polyfem/python_data` submodule. The `differentiable-api` branch
  keeps classic examples in `classic_example/` and PyTorch samples, optimization
  problems and paper examples in `differentiable_example/`.

For a fresh checkout, clone with submodules:

```powershell
git clone --recurse-submodules https://github.com/polyfem/polyfem-python.git
cd polyfem-python
```

If the repository was already cloned without submodules, initialize them before
generating, building, or running example parity tests:

```powershell
git submodule update --init --recursive
```

The heavier differentiable gradient checks also use the
`differentiability-data/` submodule by default. If you keep that data checkout
somewhere else, set `POLYFEMPY_DIFFDATA_ROOT` to that path instead.

## Current differentiable API status

`polyfempy.differentiable_api` supports scalar objectives differentiated with
respect to shape vertices, elastic LamÃ© parameters, and initial conditions.
The entry points are `diff.shape_opt(...)`, `diff.material_opt(...)`, and
`diff.initial_condition_opt(...)`. For example:

```python
diff_model = diff.model([forward_config])
shape_opt = diff.shape_opt(
    diff_model,
    vertices,
    objective=diff.Objective.STRESS_NORM,
)
loss = shape_opt()
loss.backward()
```

Use an ordinary PyTorch optimizer. Here the vertices themselves are the parameters:

```python
optimizer = torch.optim.Adam([vertices], lr=1e-7)
optimization_steps = 100
for iteration in range(optimization_steps):
    optimizer.zero_grad()
    loss = shape_opt()
    loss.backward()
    optimizer.step()
```

Optimization iterations count parameter updates. They are independent of the
physical time steps within each transient solve (`dt` and `tend`). The existing
`.optimizer(...).steps(100).optimize()` convenience syntax remains supported;
its `steps` also counts optimization iterations. When optimizing a higher-level
parameter such as angle or scale, compute its mapping inside `loss(parameter)`
on every iteration so PyTorch can differentiate the complete chain.

See the [example guide](examples/differentiable_example/README.md) for prerequisites
and runnable scripts. From the repository root, the original module command
still runs the beam example from the submodule.

```sh
python -m differentiable_example.samples.material_and_contact.material_beam
```

The experimental `diff.solve(state=..., parameters=...)` interface is
not the completed backend-backed entry point yet. Use the three objective
entry points above for differentiation through PyTorch.

### Shared parameter preparation

Inspect the loaded mesh once, outside the optimization loop:

```python
metadata = diff_model.metadata()
print(metadata.n_elements, metadata.n_dofs)

# Inside loss(...): both helpers preserve PyTorch's computation graph.
initial = metadata.uniform_initial_condition(velocity)  # velocity: [vx, vy] in 2D
lame = metadata.uniform_material(material_pair)         # pair: [lambda, mu]
```

The metadata comes from the backend's actual mesh and finite-element space,
including dimension, vertex/element counts, basis count, component count and DOF
count. DOFs are not vertices. Re-query after changing the model or mesh.
The initial-condition helper returns `(n_dofs, 2)` with columns `[u0, v0]`;
optional `displacement=` sets a uniform initial displacement instead of zero.
It currently accepts only unconstrained P1 triangle/tetrahedron displacement
spaces without periodic boundaries, and raises an error for other layouts.
Explicit FE coefficient tensors remain supported by `initial_condition_opt`.

For one material shared by all elements, optimize the pair and rebuild its
broadcast inside the loss on each call:

```python
material_pair = torch.tensor([1e5, 5e4], dtype=torch.float64, requires_grad=True)

def loss(material_pair):
    lame = metadata.uniform_material(material_pair)
    return diff.material_opt(diff_model, lame, objective=objective)()

optimizer = torch.optim.Adam([material_pair], lr=1.0)
```

Here `objective` is the scalar objective configured for your experiment. For
independent parameters per element, initialize once outside the loop instead:

```python
lame = metadata.uniform_material(torch.tensor([1e5, 5e4], dtype=torch.float64))
lame.requires_grad_(True)
optimizer = torch.optim.Adam([lame], lr=1.0)
```

Do not pass a broadcast of a trainable pair to the optimizer: that tensor is
not a leaf. Optimize the original pair, or initialize independent parameters
as above. Likewise, rebuild `uniform_initial_condition(velocity)` inside the
loss when velocity depends on a trainable parameter. Learning rates here are
illustrative and should be chosen for your loss and parameter units.

This interface requires a rebuilt C++ backend exposing
`DifferentiableSession.model_metadata`; an older backend reports a rebuild hint.

Generate the packaged API from the repository root:

```powershell
python tools\generate_polyfem_api.py
```

Run the backend-free generation and PolyFEM API parity checks:

```powershell
python tools\generate_polyfem_api.py --check
```

The generator submodule owns its own standalone test suite. The
`polyfem-python` checks only verify that the generated PolyFEM API is produced
and remains compatible with this package's examples/tests.

`tools\generate_polyfem_api.py` reads the schema from the `polyfem/` submodule.
If PolyFEM's schema references solver specs owned by the pinned PolySolve
dependency, the wrapper caches those linked specs under `build/` automatically.
When a PolyFEM build exports the complete embedded/resolved schema, prefer that
single source of truth instead:

```powershell
python tools\generate_polyfem_api.py --resolved-schema-file path\to\polyfem-resolved-spec.json --check
```

Using `--resolved-schema-file` skips automatic PolySolve cache resolution and
generates from the same full schema that PolyFEM's JSON validation uses.

Submodule revisions are compatibility pins. Do not update `polyfem/` by simply
pulling the latest commit unless `python-from-jse`, `generator-config/`, the
regenerated API, and the backend-free checks are updated together.

Older guided API, artifact, experiment, and example documentation has been
removed because it no longer matches the current API direction.
