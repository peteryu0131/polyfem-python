"""Shared solve contract helpers.

This internal module owns the parts of ``solve`` that define user-facing
semantics before the C++ backend is touched: config normalization, mesh-source
selection, and backend settings construction.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from . import tensor as T


# Older array inputs need one geometry entry to satisfy the root schema.
ARRAY_MESH_PLACEHOLDER = {"type": "ground", "height": 0.0, "enabled": True, "is_obstacle": False}


class NoMeshSourceError(ValueError):
    """Raised when a solve call has no usable JSON or array mesh source."""


@dataclass
class MeshSource:
    """Resolved mesh source for a solve call."""

    mode: str
    vertices: Optional[np.ndarray] = None
    cells: Optional[np.ndarray] = None
    body_ids: Optional[np.ndarray] = None
    boundary_ids: Optional[np.ndarray] = None
    v_backend: str = "numpy"


@dataclass
class CanonicalSolveInput:
    """Normalized config, mesh, and backend settings for a solve pipeline."""

    config: Any
    full_json: Optional[Dict[str, Any]]
    mesh_source: MeshSource
    backend_settings: Dict[str, Any]
    metadata: Dict[str, Any]


def generated_payload_from_config(cfg: Any, *, required: bool = True) -> Optional[Dict[str, Any]]:
    """Read as_dict once. A present method must always return a dictionary."""
    as_dict = getattr(cfg, "as_dict", None)
    if not callable(as_dict):
        if required:
            raise TypeError(f"cfg must expose as_dict(), got {type(cfg).__name__}")
        return None

    payload = as_dict()
    if not isinstance(payload, dict):
        raise TypeError(
            f"cfg.as_dict() must return dict, got {type(payload).__name__}"
        )
    return payload


def cfg_array_mesh_payload(cfg: Any) -> Optional[Dict[str, Any]]:
    if isinstance(cfg, dict):
        payload = cfg.get("_mesh_array_mode")
        if isinstance(payload, dict):
            return payload
        extras = cfg.get("extras")
    else:
        extras = getattr(cfg, "extras", None)
    if isinstance(extras, dict):
        payload = extras.get("_mesh_array_mode")
        if isinstance(payload, dict):
            return payload
    return None


def _load_json_payload(path: str | Path) -> Dict[str, Any]:
    json_path = Path(path).resolve()
    try:
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Configuration file not found: {json_path}. "
            "Check the path or pass cfg=model.config()."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {json_path}, line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise TypeError(f"JSON config must contain an object, got {type(payload).__name__}")
    root_path = payload.get("root_path", "")
    if isinstance(root_path, str):
        payload["root_path"] = str((json_path.parent / root_path).resolve() if root_path else json_path)
    return payload


def _payload_dict_or_raise(cfg: Any, *, context: str) -> Dict[str, Any]:
    """Borrow the input for reading. Callers copy only the values they return."""
    if isinstance(cfg, dict):
        return cfg

    for method_name in ("to_json_dict", "to_dict"):
        method = getattr(cfg, method_name, None)
        if not callable(method):
            continue
        try:
            payload = method()
        except Exception as exc:
            raise RuntimeError(f"cfg.{method_name}() failed while {context}") from exc
        if not isinstance(payload, dict):
            raise TypeError(
                f"cfg.{method_name}() must return dict while {context}, "
                f"got {type(payload).__name__}"
            )
        return payload

    raise TypeError(
        "cfg must be dict, str/Path JSON file path, generated object with as_dict(), "
        f"or expose to_dict()/to_json_dict(); got {type(cfg).__name__}"
    )


def normalize_config(cfg: Any) -> Dict[str, Any]:
    """Accept a backend-shaped dict, JSON path, or generated-style config object."""
    if not isinstance(cfg, (dict, str, Path)):
        payload = generated_payload_from_config(cfg, required=False)
        if payload is not None:
            return copy.deepcopy(payload)
    return _normalize_raw_config(cfg)


def _normalize_raw_config(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        raise ValueError("cfg (configuration) is required")
    if isinstance(cfg, (str, Path)):
        return _load_json_payload(cfg)
    return copy.deepcopy(_payload_dict_or_raise(cfg, context="normalizing config"))


def validate_config(cfg: Any) -> None:
    if hasattr(cfg, "validate"):
        cfg.validate()


def _is_finite_real(array: np.ndarray) -> bool:
    if array.dtype.kind == "f":
        return bool(np.isfinite(array).all())
    return array.dtype.kind in "iu"


def _validate_mesh_arrays(vertices: np.ndarray, cells: np.ndarray) -> None:
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3) or not len(vertices):
        raise ValueError("vertices must be a non-empty array with shape (n, 2) or (n, 3).")
    if not _is_finite_real(vertices):
        raise ValueError("vertices must contain finite real coordinates; remove NaN and infinity.")
    if cells.ndim != 2 or not cells.size:
        raise ValueError("cells must be a non-empty 2D array, with one element per row.")
    if not _is_finite_real(cells):
        raise ValueError("cells must contain finite integer vertex indices.")
    if cells.dtype.kind == "f" and not np.equal(cells, np.floor(cells)).all():
        raise ValueError("cells must contain integer vertex indices; fractional indices are invalid.")
    max_index = cells.max()
    if cells.min() < 0 or max_index >= len(vertices):
        raise ValueError(
            f"cells contains a vertex index outside 0..{len(vertices) - 1}. "
            "Use zero-based indices into vertices."
        )
    if max_index > np.iinfo(np.int32).max:
        raise ValueError("cells indices exceed the int32 range supported by the backend.")


def _promote_materials_to_list(payload: Dict[str, Any], *, infer_type_from_pde: bool = False) -> None:
    materials = payload.get("materials")
    if not isinstance(materials, dict):
        return
    if infer_type_from_pde and "type" not in materials:
        pde = payload.get("pde", "LinearElasticity")
        materials = {**materials, "type": "Laplacian" if pde == "Poisson" else "LinearElasticity"}
    payload["materials"] = [materials]


def merge_user_cfg_over_full_json(cfg: Any, full_json: Dict[str, Any]) -> Dict[str, Any]:
    cfg_dict = _payload_dict_or_raise(cfg, context="merging Python-side config over full JSON")

    merged = dict(full_json) if isinstance(full_json, dict) else {}
    merged.update((key, value) for key, value in cfg_dict.items() if key != "extras")
    extras = cfg_dict.get("extras")

    if isinstance(extras, dict) and "_root_path" in extras:
        merged["root_path"] = extras["_root_path"]
    elif isinstance(full_json, dict) and "root_path" in full_json:
        merged["root_path"] = full_json["root_path"]

    return copy.deepcopy(merged)


def build_full_json(cfg: Any) -> Optional[Dict[str, Any]]:
    full_json, _ = _mesh_inputs(cfg)
    return full_json


def _mesh_inputs(cfg: Any) -> tuple[Optional[dict], Optional[dict]]:
    """Return file settings or the embedded array mesh after validation."""
    validate_config(cfg)
    array_payload = cfg_array_mesh_payload(cfg)
    if array_payload is not None:
        return None, array_payload

    cfg_dict = _payload_dict_or_raise(cfg, context="building full JSON settings")
    extras = cfg_dict.get("extras")
    if isinstance(extras, dict) and "_full_json_config" in extras:
        return merge_user_cfg_over_full_json(cfg_dict, extras["_full_json_config"]), None

    if "geometry" not in cfg_dict and not cfg_dict.get("common"):
        return None, None

    settings = {key: value for key, value in cfg_dict.items() if key not in ("extras", "_mesh_array_mode")}
    return copy.deepcopy(settings), None


def choose_mesh_source(
    vertices: Any,
    cells: Any,
    full_json: Optional[Dict[str, Any]],
    *,
    dtype: Any = None,
    cfg: Any = None,
    array_payload: Optional[dict] = None,
) -> MeshSource:
    """Resolve the real mesh source for this solve.

    Explicit partial array input is an error even when JSON geometry exists,
    because silently falling back would change the user's requested data binding.
    """
    if (vertices is None) ^ (cells is None):
        raise ValueError("array mode requires both vertices and cells")

    if cfg is not None:
        array_payload = cfg_array_mesh_payload(cfg)
    used_cfg_array_payload = False
    if vertices is None and cells is None and array_payload is not None:
        vertices = array_payload.get("vertices")
        cells = array_payload.get("cells")
        used_cfg_array_payload = True
        if vertices is None or cells is None:
            raise ValueError("guided array mesh payload requires both vertices and cells")

    if vertices is not None and cells is not None:
        V_np, v_backend = T.as_numpy(vertices, dtype=dtype)
        C_np, _ = T.as_numpy(cells)
        _validate_mesh_arrays(V_np, C_np)
        body_ids_np = None
        boundary_ids_np = None
        if used_cfg_array_payload and array_payload is not None:
            if array_payload.get("body_ids") is not None:
                body_ids_np = np.asarray(array_payload["body_ids"], dtype=np.int32).reshape(-1)
            if array_payload.get("boundary_ids") is not None:
                boundary_ids_np = np.asarray(array_payload["boundary_ids"], dtype=np.int32).reshape(-1)
        return MeshSource(
            mode="guided_array" if used_cfg_array_payload else "array",
            vertices=V_np,
            cells=C_np.astype(np.int32, copy=False),
            body_ids=body_ids_np,
            boundary_ids=boundary_ids_np,
            v_backend=v_backend,
        )

    if full_json is not None and ("geometry" in full_json or full_json.get("common")):
        return MeshSource(mode="json", v_backend="numpy")

    raise NoMeshSourceError(
        "Either provide vertices/cells arrays, or use JSON config with geometry (mesh files)"
    )


def _strip_guided_array_placeholders(settings: Dict[str, Any]) -> None:
    geometry = settings.get("geometry")
    if not isinstance(geometry, list):
        return
    kept = []
    for entry in geometry:
        if isinstance(entry, dict) and str(entry.get("mesh", "")).startswith("__array_body__:"):
            continue
        kept.append(entry)
    if kept:
        settings["geometry"] = kept
    else:
        settings.pop("geometry", None)


def _array_settings_payload(cfg: dict, mesh_source: MeshSource) -> dict:
    """Supply the geometry and material shapes required for an array mesh."""
    settings = dict(cfg)
    if mesh_source.mode == "guided_array":
        _strip_guided_array_placeholders(settings)
    materials = settings.get("materials")
    # A list assigns materials by body ID. An untagged object applies to every body.
    if (
        settings.get("geometry")
        and isinstance(materials, dict)
        and "type" in materials
        and "id" not in materials
    ):
        return settings
    if "geometry" not in settings:
        settings["geometry"] = [ARRAY_MESH_PLACEHOLDER.copy()]
    _promote_materials_to_list(settings, infer_type_from_pde=True)
    return settings


def prepare_canonical_solve_input(
    *,
    vertices: Any,
    cells: Any,
    cfg: Any,
    dtype: Any = None,
) -> CanonicalSolveInput:
    """Normalize config, resolve mesh source, and build backend settings once."""
    from ..generated_api.generated_class import export_backend_settings

    payload = generated_payload_from_config(cfg, required=False)
    if payload is not None:
        full_json = payload
        mesh_source = choose_mesh_source(vertices, cells, full_json, dtype=dtype, cfg=cfg)
    else:
        cfg = _normalize_raw_config(cfg)
        full_json, array_payload = _mesh_inputs(cfg)
        mesh_source = choose_mesh_source(vertices, cells, full_json, dtype=dtype, array_payload=array_payload)
    metadata = {"mesh_source": mesh_source.mode}
    if payload is not None:
        profile = "generated"
        metadata["config_source"] = "generated"
    elif mesh_source.mode == "json":
        assert full_json is not None  # choose_mesh_source requires it for file meshes.
        payload = full_json
        profile = "raw"
    else:
        payload = _array_settings_payload(cfg, mesh_source)
        profile = "array"
    return CanonicalSolveInput(
        config=cfg,
        full_json=full_json,
        mesh_source=mesh_source,
        backend_settings=export_backend_settings(payload, profile=profile),
        metadata=metadata,
    )
