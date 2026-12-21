"""Backend contract helpers for the new differentiable API."""

from __future__ import annotations

from typing import Any

from ._optimization_schema_data import PARAMETER_MAPPINGS as _PARAMETER_MAPPINGS


REQUIRED_BACKEND_SYMBOLS = ("DifferentiableSession",)

REQUIRED_SESSION_METHODS = (
    "set_settings",
    "set_objective",
    "set_shape_parameter",
    "solve",
    "backward_shape",
)

REQUIRED_SHAPE_SOLVE_SESSION_METHODS = (
    "set_settings",
    "set_objective",
    "set_shape_vertices",
    "solve",
    "backward_shape",
)

REQUIRED_MATERIAL_OPT_SESSION_METHODS = (
    "set_settings",
    "set_objective",
    "set_material_lame_parameters",
    "solve_material_objective",
    "backward_material",
)

REQUIRED_INITIAL_CONDITION_OPT_SESSION_METHODS = (
    "set_settings",
    "set_objective",
    "initial_condition_dof_count",
    "set_initial_condition_parameters",
    "solve_initial_condition_objective",
    "backward_initial_condition",
)

OPT_PARAMETER_KINDS = tuple(_PARAMETER_MAPPINGS)

# Execution support for the parameter API is independent of the schema and
# of the separate control-object entry points. New schema types default to off.
SUPPORTED_PARAMETER_KINDS = ("shape", "elastic", "initial")
UNSUPPORTED_OPT_PARAMETER_KINDS = tuple(
    kind for kind in OPT_PARAMETER_KINDS if kind not in SUPPORTED_PARAMETER_KINDS
)


class BackendContractError(RuntimeError):
    """Raised when the compiled backend does not expose the D4-B MVP surface."""


def declared_opt_parameter_kinds() -> tuple[str, ...]:
    """Return native opt parameter kinds classified by this MVP policy."""

    return OPT_PARAMETER_KINDS


def require_shape_mvp_backend(backend: Any) -> type:
    """Return the backend DifferentiableSession type if it satisfies D4-B."""

    session_type = getattr(backend, "DifferentiableSession", None)
    if session_type is None:
        raise BackendContractError(
            "The compiled backend must expose DifferentiableSession for the "
            "direct shape differentiable MVP."
        )

    missing = [
        method
        for method in REQUIRED_SESSION_METHODS
        if not callable(getattr(session_type, method, None))
    ]
    if missing:
        joined = ", ".join(missing)
        raise BackendContractError(
            "DifferentiableSession is missing required method(s): "
            f"{joined}."
        )

    return session_type


def require_shape_solve_backend(backend: Any) -> type:
    """Return the backend session type required by diff_model.shape(...)."""

    session_type = getattr(backend, "DifferentiableSession", None)
    if session_type is None:
        raise BackendContractError(
            "The compiled backend must expose DifferentiableSession for "
            "differentiable shape solves."
        )

    missing = [
        method
        for method in REQUIRED_SHAPE_SOLVE_SESSION_METHODS
        if not callable(getattr(session_type, method, None))
    ]
    if missing:
        joined = ", ".join(missing)
        raise BackendContractError(
            "DifferentiableSession is missing required shape solve method(s): "
            f"{joined}."
        )

    return session_type


def require_material_enu_backend(backend: Any) -> type:
    """Check the optional E/nu bridge without restricting the direct Lame API."""
    session = require_material_opt_backend(backend)
    missing = [name for name in ("_material_stress_scale", "_material_enu_to_lame",
                                 "_material_enu_backward") if not callable(getattr(backend, name, None))]
    missing += [name for name in ("model_metadata", "settings")
                if not callable(getattr(session, name, None))]
    if missing:
        raise BackendContractError("Rebuild the backend for E/nu materials; missing: " + ", ".join(missing))
    return session


def require_material_opt_backend(backend: Any) -> type:
    """Return the backend session type required by diff.material_opt(...)."""

    session_type = getattr(backend, "DifferentiableSession", None)
    if session_type is None:
        raise BackendContractError(
            "The compiled backend must expose DifferentiableSession for "
            "differentiable material objectives."
        )

    missing = [
        method
        for method in REQUIRED_MATERIAL_OPT_SESSION_METHODS
        if not callable(getattr(session_type, method, None))
    ]
    if missing:
        joined = ", ".join(missing)
        raise BackendContractError(
            "DifferentiableSession is missing required material method(s): "
            f"{joined}."
        )

    return session_type


def require_initial_condition_opt_backend(backend: Any) -> type:
    """Return the backend session type required by diff.initial_condition_opt(...)."""

    session_type = getattr(backend, "DifferentiableSession", None)
    if session_type is None:
        raise BackendContractError(
            "The compiled backend must expose DifferentiableSession for "
            "differentiable initial-condition objectives."
        )

    missing = [
        method
        for method in REQUIRED_INITIAL_CONDITION_OPT_SESSION_METHODS
        if not callable(getattr(session_type, method, None))
    ]
    if missing:
        joined = ", ".join(missing)
        raise BackendContractError(
            "DifferentiableSession is missing required initial-condition "
            f"method(s): {joined}."
        )

    return session_type


__all__ = [
    "BackendContractError",
    "OPT_PARAMETER_KINDS",
    "REQUIRED_BACKEND_SYMBOLS",
    "REQUIRED_INITIAL_CONDITION_OPT_SESSION_METHODS",
    "REQUIRED_MATERIAL_OPT_SESSION_METHODS",
    "REQUIRED_SHAPE_SOLVE_SESSION_METHODS",
    "REQUIRED_SESSION_METHODS",
    "SUPPORTED_PARAMETER_KINDS",
    "UNSUPPORTED_OPT_PARAMETER_KINDS",
    "declared_opt_parameter_kinds",
    "require_initial_condition_opt_backend",
    "require_material_opt_backend",
    "require_shape_solve_backend",
    "require_shape_mvp_backend",
]
