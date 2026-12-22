"""Backend adapter helpers for the VarForm forward solve pipeline.

This module owns only the mechanics of talking to the compiled PolyFEM
VarForm binding: constructing the backend solver, applying settings, attaching
array meshes, and calling ``solve``. User-facing config and mesh-source
semantics live in ``_solve_contract.py``; the final backend bundle is converted
in ``solve.py``.
"""

from __future__ import annotations

import importlib
import json
from typing import Any, Callable, Dict, Optional

from ._solve_contract import ARRAY_MESH_PLACEHOLDER, MeshSource


def build_solver():
    """Instantiate the compiled VarForm Solver binding."""
    try:
        import polyfempy as pf
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "polyfempy bindings not found. Please install/compile them first."
        ) from exc

    if not getattr(pf, "cpp_backend_available", lambda: False)():
        err = getattr(pf, "cpp_backend_error", lambda: None)()
        raise RuntimeError(
            "C++ backend not loaded. Install a wheel for your Python version "
            "and platform, or follow BUILD.md to build from source. "
            f"Import error: {err}"
        )

    core = importlib.import_module("polyfempy.polyfempy")
    if not hasattr(core, "Solver"):
        raise RuntimeError("Compiled VarForm backend must expose Solver.")

    return core.Solver()


def _require_solver_method(solver, name: str, error: str | None = None) -> Callable:
    method = getattr(solver, name, None)
    if not callable(method):
        raise RuntimeError(error or f"Compiled VarForm Solver is missing {name}(...).")
    return method


def _apply_settings_json(solver, settings_json: str) -> None:
    set_settings = _require_solver_method(solver, "set_settings")
    try:
        set_settings(settings_json, strict_validation=True)
    except RuntimeError as exc:
        from ..generated_api.generated_class import required_fields_hint

        hint = required_fields_hint(json.loads(settings_json))
        if hint:
            raise RuntimeError(f"{exc}. {hint}") from exc
        raise


def _array_uses_geometry_settings(settings: Dict[str, Any]) -> bool:
    geometry = settings.get("geometry", [])
    entries = [geometry] if isinstance(geometry, dict) else geometry
    if entries == [ARRAY_MESH_PLACEHOLDER] or not entries:
        return False
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("Array mesh geometry must be an object or a list of objects.")
    from ..generated_api.generated_class import RUNTIME_DEFAULTS

    deformable = [
        entry for entry in entries
        if entry.get("enabled", RUNTIME_DEFAULTS["/geometry/*/enabled"])
        and not entry.get("is_obstacle", RUNTIME_DEFAULTS["/geometry/*/is_obstacle"])
    ]
    if len(deformable) != 1:
        raise ValueError(
            "An array mesh requires exactly one enabled deformable geometry entry. "
            "Use solve(cfg=...) to load multiple meshes from files."
        )
    if deformable[0].get("type", RUNTIME_DEFAULTS["/geometry/*/type"]) != "mesh":
        raise ValueError("An array mesh requires a deformable geometry entry of type 'mesh'.")
    return True


def configure_solver(
    solver,
    settings: Dict[str, Any],
    mesh_source: MeshSource,
) -> None:
    """Set settings and load or attach the mesh."""
    from_file = mesh_source.mode == "json"
    if not from_file:
        if mesh_source.body_ids is not None:
            raise NotImplementedError(
                "VarForm array mode does not support Python-side body_ids. "
                "Use model selections, or put body tags in a mesh file."
            )
        if mesh_source.boundary_ids is not None:
            raise NotImplementedError(
                "VarForm array mode does not support Python-side boundary_ids. "
                "Use model selections, or put boundary tags in a mesh file."
            )

    if from_file:
        load_mesh = _require_solver_method(solver, "load_mesh_from_settings")
        _apply_settings_json(solver, json.dumps(settings))
        load_mesh()
    elif _array_uses_geometry_settings(settings):
        set_settings_with_mesh = _require_solver_method(
            solver,
            "set_settings_with_mesh",
            "This native backend cannot apply geometry selections to array meshes. "
            "Install a matching package or rebuild the C++ backend using BUILD.md.",
        )
        set_settings_with_mesh(json.dumps(settings), mesh_source.vertices, mesh_source.cells)
    else:
        set_mesh = _require_solver_method(solver, "set_mesh")
        _apply_settings_json(solver, json.dumps(settings))
        set_mesh(mesh_source.vertices, mesh_source.cells)


def apply_sidesets(solver, sidesets_func: Optional[Callable]) -> None:
    """Reject the old Python-side sideset mutation hook.

    New VarForm solves should receive boundary information through settings and
    mesh data before ``load_mesh``/``set_mesh``. The old hook depended on
    mutating the backend mesh object after loading.
    """
    if sidesets_func is None:
        return
    raise NotImplementedError(
        "sidesets_func is not supported by the VarForm runtime. "
        "Encode boundary ids in the mesh/config before calling solve()."
    )


def _resolve_log_level(full_json: Optional[dict]) -> int:
    if not (full_json and "output" in full_json and "log" in full_json["output"]):
        return 2
    log_cfg = full_json["output"]["log"]
    from ..generated_api.generated_class import RUNTIME_DEFAULTS

    log_level = log_cfg.get("level", RUNTIME_DEFAULTS["/output/log/level"])
    if isinstance(log_level, int) and not isinstance(log_level, bool):
        return max(0, min(6, log_level))

    if isinstance(log_level, str) and log_level.strip().isdigit():
        return max(0, min(6, int(log_level.strip())))

    log_level_map = {
        "trace": 0,
        "debug": 1,
        "info": 2,
        "warn": 3,
        "warning": 3,
        "error": 4,
        "critical": 5,
        "off": 6,
    }
    if isinstance(log_level, str):
        return log_level_map.get(log_level.lower(), 2)
    return 2


def run_solver_stage(solver, full_json: Optional[dict]):
    """Run the VarForm backend solve entry point and return its raw result."""
    solve = _require_solver_method(
        solver, "solve", "Compiled VarForm backend requires solve entry point."
    )
    return solve(log_level=_resolve_log_level(full_json))


__all__ = [
    "apply_sidesets",
    "build_solver",
    "configure_solver",
    "run_solver_stage",
]
