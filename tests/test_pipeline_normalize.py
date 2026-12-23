"""Pure-Python tests for cfg and mesh normalization.

The solve path now accepts backend-shaped dicts, JSON paths, and generated
objects directly. It no longer bridges through SimulationConfig.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "python") not in sys.path:
    sys.path.insert(0, str(_REPO / "python"))

from polyfempy.runtime._solve_backend import configure_solver  # noqa: E402
from polyfempy.runtime._solve_contract import (  # noqa: E402
    MeshSource,
    build_full_json,
    choose_mesh_source,
    merge_user_cfg_over_full_json,
    normalize_config as normalize_cfg,
    prepare_canonical_solve_input,
)


_MINIMAL_FULL = {
    "pde": "LinearElasticity",
    "discr_order": 1,
    "materials": [{"type": "LinearElasticity", "E": 20, "nu": 0.3}],
    "boundary_conditions": {},
    "geometry": [{"mesh": "beam.msh"}],
}


class NormalizeCfgTests(unittest.TestCase):
    def test_accepts_plain_dict(self):
        cfg = normalize_cfg(dict(_MINIMAL_FULL))
        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg["pde"], "LinearElasticity")

    def test_plain_dict_is_copied(self):
        original = dict(_MINIMAL_FULL)
        cfg = normalize_cfg(original)
        cfg["pde"] = "Poisson"
        self.assertEqual(original["pde"], "LinearElasticity")

    def test_accepts_json_file_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(_MINIMAL_FULL), encoding="utf-8")
            cfg = normalize_cfg(str(path))
        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg["root_path"], str(path.resolve()))

    def test_accepts_generated_config_object_with_as_dict(self):
        class GeneratedConfig:
            def as_dict(self):
                return dict(_MINIMAL_FULL)

        cfg = normalize_cfg(GeneratedConfig())

        self.assertIsInstance(cfg, dict)
        self.assertEqual(cfg["geometry"], [{"mesh": "beam.msh"}])

    def test_none_raises_value_error(self):
        with self.assertRaises(ValueError):
            normalize_cfg(None)

    def test_bad_type_raises_type_error(self):
        for bad in (123, 1.5, ["a"], object()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    normalize_cfg(bad)


class BuildFullJsonTests(unittest.TestCase):
    def test_returns_full_json_for_backend_dict(self):
        fj = build_full_json(dict(_MINIMAL_FULL))
        assert isinstance(fj, dict)
        self.assertEqual(fj["pde"], "LinearElasticity")
        self.assertEqual(fj["geometry"], [{"mesh": "beam.msh"}])

    def test_json_mode_preserves_material_dict_shape(self):
        cfg = {
            "pde": "LinearElasticity",
            "materials": {"type": "LinearElasticity", "E": 20, "nu": 0.3},
            "geometry": [{"mesh": "beam.msh"}],
        }
        fj = build_full_json(cfg)
        assert fj is not None
        self.assertEqual(
            fj["materials"],
            {"type": "LinearElasticity", "E": 20, "nu": 0.3},
        )

    def test_payload_override_wins_over_original_full_json(self):
        cfg = {
            "extras": {"_full_json_config": dict(_MINIMAL_FULL)},
            "discr_order": 2,
        }
        fj = build_full_json(cfg)
        assert fj is not None
        self.assertEqual(fj["discr_order"], 2)
        self.assertEqual(fj["geometry"], _MINIMAL_FULL["geometry"])

    def test_returns_none_when_no_geometry(self):
        cfg = {"pde": "LinearElasticity", "materials": {"E": 2100, "nu": 0.3}}
        fj = build_full_json(cfg)
        self.assertIsNone(fj)

    def test_only_copy_values_that_reach_the_merged_json(self):
        class Discarded:
            def __deepcopy__(self, memo):
                raise AssertionError("discarded config should not be copied")

        cfg = {
            "extras": {
                "_full_json_config": {
                    "geometry": [{"mesh": "base.msh"}],
                    "solver": Discarded(),
                    "root_path": "base",
                },
                "_root_path": "override",
            },
            "solver": {"settings": [1]},
        }
        result = build_full_json(cfg)
        self.assertEqual(result["root_path"], "override")
        result["geometry"][0]["mesh"] = "other.msh"
        result["solver"]["settings"].append(2)
        self.assertEqual(cfg["extras"]["_full_json_config"]["geometry"][0]["mesh"], "base.msh")
        self.assertEqual(cfg["solver"]["settings"], [1])

    def test_raises_when_cfg_to_dict_raises(self):
        class BrokenCfg:
            def to_dict(self):
                raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, r"cfg\.to_dict\(\) failed"):
            build_full_json(BrokenCfg())


class MergeUserCfgOverFullJsonTests(unittest.TestCase):
    def test_python_side_keys_overlay_original_full_json(self):
        full_json = dict(_MINIMAL_FULL)
        merged = merge_user_cfg_over_full_json({"discr_order": 3}, full_json)
        self.assertEqual(merged["discr_order"], 3)
        self.assertEqual(merged["geometry"], full_json["geometry"])

    def test_root_path_preserved_from_extras_when_present(self):
        full_json = dict(_MINIMAL_FULL)
        full_json["root_path"] = "/tmp/legacy"
        cfg = {"extras": {"_root_path": "/tmp/new"}}
        merged = merge_user_cfg_over_full_json(cfg, full_json)
        self.assertEqual(merged["root_path"], "/tmp/new")

    def test_root_path_falls_back_to_full_json_when_extras_absent(self):
        full_json = dict(_MINIMAL_FULL)
        full_json["root_path"] = "/tmp/legacy"
        merged = merge_user_cfg_over_full_json({}, full_json)
        self.assertEqual(merged["root_path"], "/tmp/legacy")

    def test_raises_when_cfg_to_dict_fails(self):
        class BrokenCfg:
            def to_dict(self):
                raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, r"cfg\.to_dict\(\) failed"):
            merge_user_cfg_over_full_json(BrokenCfg(), {"a": 1})


class ChooseMeshSourceTests(unittest.TestCase):
    def test_mesh_source_is_the_only_normalized_mesh_contract(self):
        import polyfempy.runtime._solve_contract as contract

        self.assertFalse(hasattr(contract, "NormalizedInputs"))
        self.assertFalse(hasattr(contract, "inputs_from_mesh_source"))
        self.assertFalse(hasattr(contract, "normalize_mesh_inputs"))

    def test_array_mode_returns_numpy_arrays(self):
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        C = np.array([[0, 1, 2]], dtype=np.int64)
        mesh_source = choose_mesh_source(V, C, None, dtype=None)
        self.assertIsInstance(mesh_source, MeshSource)
        self.assertEqual(mesh_source.mode, "array")
        assert mesh_source.vertices is not None
        self.assertEqual(mesh_source.vertices.shape, (3, 2))
        assert mesh_source.cells is not None
        self.assertEqual(mesh_source.cells.dtype, np.int32)
        self.assertEqual(mesh_source.v_backend, "numpy")

    def test_json_mode_when_full_json_has_geometry_and_no_arrays(self):
        full_json = {"geometry": [{"mesh": "beam.msh"}]}
        mesh_source = choose_mesh_source(None, None, full_json, dtype=None)
        self.assertEqual(mesh_source.mode, "json")
        self.assertIsNone(mesh_source.vertices)
        self.assertIsNone(mesh_source.cells)

    def test_neither_arrays_nor_geometry_raises(self):
        with self.assertRaises(ValueError):
            choose_mesh_source(None, None, None, dtype=None)
        with self.assertRaises(ValueError):
            choose_mesh_source(None, None, {"pde": "LinearElasticity"}, dtype=None)

    def test_arrays_override_json_mode_when_both_provided(self):
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        C = np.array([[0, 1, 2]], dtype=np.int32)
        full_json = {"geometry": [{"mesh": "beam.msh"}]}
        mesh_source = choose_mesh_source(V, C, full_json, dtype=None)
        self.assertEqual(mesh_source.mode, "array")
        self.assertIsNotNone(mesh_source.vertices)

    def test_partial_array_input_raises_even_when_json_geometry_exists(self):
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        full_json = {"geometry": [{"mesh": "beam.msh"}]}

        with self.assertRaisesRegex(ValueError, "array mode requires both vertices and cells"):
            choose_mesh_source(V, None, full_json, dtype=None)


class CanonicalSolverSettingsTests(unittest.TestCase):
    def test_nested_snapshots_do_not_mutate_caller_or_each_other(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                data = {"geometry": [{"mesh": "beam.msh"}]}
                cfg = {"extras": {"_full_json_config": data}} if legacy else data
                canonical = prepare_canonical_solve_input(vertices=None, cells=None, cfg=cfg)
                canonical.backend_settings["geometry"][0]["mesh"] = "backend.msh"
                self.assertEqual(canonical.full_json["geometry"][0]["mesh"], "beam.msh")
                canonical.full_json["geometry"][0]["mesh"] = "full.msh"
                config = canonical.config["extras"]["_full_json_config"] if legacy else canonical.config
                self.assertEqual(config["geometry"][0]["mesh"], "beam.msh")
                config["geometry"][0]["mesh"] = "config.msh"
                self.assertEqual(data["geometry"][0]["mesh"], "beam.msh")

    def test_prepare_canonical_solve_input_for_json_mode(self):
        canonical = prepare_canonical_solve_input(
            vertices=None,
            cells=None,
            cfg=dict(_MINIMAL_FULL),
            dtype=None,
        )

        self.assertEqual(canonical.mesh_source.mode, "json")
        self.assertEqual(canonical.metadata["mesh_source"], "json")
        self.assertIn("geometry", canonical.backend_settings)
        self.assertNotIn("common", canonical.backend_settings)

    def test_prepare_canonical_solve_input_for_generated_object_uses_generated_path(self):
        class GeneratedConfig:
            def as_dict(self):
                return {
                    "geometry": [{"mesh": "beam.msh"}],
                    "materials": [{"type": "LinearElasticity", "E": 20.0, "nu": 0.3}],
                    "solver": {"new_backend_option": False},
                }

        generated = GeneratedConfig()
        canonical = prepare_canonical_solve_input(
            vertices=None,
            cells=None,
            cfg=generated,
            dtype=None,
        )

        self.assertIs(canonical.config, generated)
        self.assertEqual(canonical.metadata["config_source"], "generated")
        self.assertEqual(canonical.mesh_source.mode, "json")
        self.assertFalse(canonical.backend_settings["solver"]["new_backend_option"])

    def test_generated_export_is_looked_up_and_called_once(self):
        events = []

        class Generated:
            @property
            def as_dict(self):
                events.append("lookup")
                return self.export

            def export(self):
                events.append("export")
                return dict(_MINIMAL_FULL)

        canonical = prepare_canonical_solve_input(vertices=None, cells=None, cfg=Generated())
        self.assertEqual(events, ["lookup", "export"])
        self.assertEqual(canonical.metadata["config_source"], "generated")

    def test_embedded_mesh_is_read_once_after_validation(self):
        events = []

        class Config(dict):
            def validate(self):
                events.append("validate")
                self["_mesh_array_mode"] = {
                    "vertices": [[0, 0], [1, 0], [0, 1]],
                    "cells": [[0, 1, 2]],
                }

            def get(self, key, default=None):
                if key == "_mesh_array_mode":
                    events.append("mesh")
                return super().get(key, default)

        canonical = prepare_canonical_solve_input(vertices=None, cells=None, cfg=Config())
        self.assertEqual(events, ["validate", "mesh"])
        self.assertEqual(canonical.mesh_source.mode, "guided_array")
        self.assertIsNone(canonical.full_json)

    def test_partial_arrays_fail_before_reading_generated_extras(self):
        class Generated:
            def as_dict(self):
                return dict(_MINIMAL_FULL)

            @property
            def extras(self):
                raise AssertionError("Partial array input should fail before reading extras")

        with self.assertRaisesRegex(ValueError, "both vertices and cells"):
            prepare_canonical_solve_input(vertices=[[0, 0]], cells=None, cfg=Generated())

    def test_prepare_canonical_solve_input_for_direct_array_mode(self):
        cfg = {"pde": "LinearElasticity", "materials": {"E": 20.0, "nu": 0.3}}
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        C = np.array([[0, 1, 2]], dtype=np.int64)

        canonical = prepare_canonical_solve_input(
            vertices=V,
            cells=C,
            cfg=cfg,
            dtype=None,
        )

        self.assertEqual(canonical.mesh_source.mode, "array")
        self.assertEqual(canonical.metadata["mesh_source"], "array")
        assert canonical.mesh_source.cells is not None
        self.assertEqual(canonical.mesh_source.cells.dtype, np.int32)
        self.assertEqual(canonical.backend_settings["geometry"][0]["type"], "ground")
        self.assertEqual(canonical.backend_settings["materials"][0]["type"], "LinearElasticity")

    def test_array_mode_leaves_output_schema_validation_to_backend(self):
        V = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        C = np.array([[0, 1, 2]], dtype=np.int64)
        output = {
            "directory": "out",
            "future_backend_option": {"enabled": True},
        }
        cfg = {
            "pde": "LinearElasticity",
            "materials": {"E": 20.0, "nu": 0.3},
            "output": output,
        }

        canonical = prepare_canonical_solve_input(
            vertices=V,
            cells=C,
            cfg=cfg,
            dtype=None,
        )

        self.assertEqual(canonical.backend_settings["output"], output)

    def test_prepare_canonical_solve_input_for_guided_array_mode(self):
        cfg = {
            "pde": "LinearElasticity",
            "materials": {"E": 20.0, "nu": 0.3},
            "extras": {
                "_mesh_array_mode": {
                    "vertices": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                    "cells": np.array([[0, 1, 2]], dtype=np.int32),
                    "body_ids": np.array([3], dtype=np.int32),
                }
            },
        }

        canonical = prepare_canonical_solve_input(
            vertices=None,
            cells=None,
            cfg=cfg,
            dtype=None,
        )

        self.assertEqual(canonical.mesh_source.mode, "guided_array")
        self.assertEqual(canonical.metadata["mesh_source"], "guided_array")
        np.testing.assert_array_equal(canonical.mesh_source.body_ids, np.array([3], dtype=np.int32))
        self.assertNotIn("extras", canonical.backend_settings)

    def test_guided_array_placeholder_is_removed_from_backend_settings(self):
        cfg = {
            "pde": "LinearElasticity",
            "geometry": [{"mesh": "__array_body__:beam"}],
            "materials": {"E": 20.0, "nu": 0.3},
        }
        cfg["_mesh_array_mode"] = {
            "vertices": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            "cells": [[0, 1, 2]],
            "body_ids": [1],
        }
        settings = prepare_canonical_solve_input(cfg=cfg, vertices=None, cells=None).backend_settings

        self.assertNotIn("__array_body__", json.dumps(settings))
        self.assertEqual(
            settings["geometry"],
            [{"type": "ground", "height": 0.0, "enabled": True, "is_obstacle": False}],
        )
        self.assertIsInstance(settings["materials"], list)

    def test_common_nulls_and_file_paths_follow_the_input_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / "beam.msh").touch()
            payload = {
                "geometry": [{"mesh": "beam.msh"}], "common": "shared.json",
                "output": {"log": None}, "root_path": str(folder),
            }
            path = folder / "case.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            class Generated:
                def as_dict(self):
                    return payload

            for cfg in (path, payload):
                raw = prepare_canonical_solve_input(cfg=cfg, vertices=None, cells=None)
                self.assertEqual(raw.backend_settings, payload)
            generated = prepare_canonical_solve_input(cfg=Generated(), vertices=None, cells=None)
            self.assertEqual(generated.backend_settings["output"], {})
            self.assertEqual(generated.backend_settings["geometry"], payload["geometry"])

            del payload["common"]
            raw = prepare_canonical_solve_input(cfg=payload, vertices=None, cells=None)
            self.assertEqual(raw.backend_settings["output"], {})
            self.assertEqual(raw.backend_settings["geometry"], [{"mesh": str(folder / "beam.msh")}])
            self.assertEqual(payload["output"], {"log": None})
            self.assertEqual(payload["geometry"], [{"mesh": "beam.msh"}])

    def test_generated_config_preserves_supported_output_log_level(self):
        from polyfempy.generated_api import generated_api as polyfem

        cfg = polyfem.config(
            materials=[
                polyfem.linear_elasticity(
                    E=20.0,
                    nu=0.3,
                    id=1,
                )
            ],
            geometry=[
                polyfem.mesh(
                    mesh="beam.msh",
                )
            ],
            output=polyfem.output(
                log=polyfem.output_log(
                    level=4,
                )
            ),
        )

        canonical = prepare_canonical_solve_input(
            vertices=None,
            cells=None,
            cfg=cfg,
            dtype=None,
        )

        assert canonical.full_json is not None
        self.assertEqual(canonical.full_json["output"]["log"]["level"], 4)
        self.assertEqual(canonical.backend_settings["output"]["log"]["level"], 4)


class ConfigureSolverContractTests(unittest.TestCase):
    def test_array_configure_uses_prebuilt_backend_settings(self):
        class FakeSolver:
            def __init__(self):
                self.settings_json = None
                self.strict_validation = None
                self.mesh_args = None

            def set_settings(self, settings_json, strict_validation=False):
                self.settings_json = settings_json
                self.strict_validation = strict_validation

            def set_mesh(self, vertices, cells):
                self.mesh_args = (vertices, cells)

        mesh_source = MeshSource(
            mode="guided_array",
            vertices=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            cells=np.array([[0, 1, 2]], dtype=np.int32),
            body_ids=None,
            boundary_ids=None,
            v_backend="numpy",
        )
        backend_settings = {
            "pde": "LinearElasticity",
            "geometry": [{"type": "ground", "height": 0.0, "enabled": True, "is_obstacle": False}],
            "materials": [{"type": "LinearElasticity", "E": 20.0, "nu": 0.3}],
        }
        solver = FakeSolver()

        configure_solver(solver, backend_settings, mesh_source)

        assert solver.settings_json is not None
        self.assertNotIn("__array_body__", solver.settings_json)
        self.assertIs(solver.strict_validation, True)
        assert solver.mesh_args is not None
        self.assertEqual(solver.mesh_args[1].dtype, np.int32)

    def test_array_configure_rejects_python_side_mesh_ids_for_varform_runtime(self):
        class FakeSolver:
            def set_settings(self, settings_json, strict_validation=False):
                pass

            def set_mesh(self, vertices, cells):
                pass

        mesh_source = MeshSource(
            mode="guided_array",
            vertices=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            cells=np.array([[0, 1, 2]], dtype=np.int32),
            body_ids=np.array([1], dtype=np.int32),
            boundary_ids=None,
            v_backend="numpy",
        )

        with self.assertRaisesRegex(NotImplementedError, "body_ids"):
            configure_solver(
                FakeSolver(),
                mesh_source=mesh_source,
                settings={
                    "pde": "LinearElasticity",
                    "geometry": [{"type": "ground", "height": 0.0}],
                    "materials": [{"type": "LinearElasticity", "E": 20.0, "nu": 0.3}],
                },
            )


if __name__ == "__main__":
    unittest.main()
