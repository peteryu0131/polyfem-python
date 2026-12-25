"""Exercise the real CMake packaging entry point without compiling the solver."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from tools.check_distribution import PACKAGE_FILES

ROOT = Path(__file__).resolve().parents[1]


def test_build_backend_and_install_layout():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["build-system"]["build-backend"] == "scikit_build_core.build"
    settings = project["tool"]["scikit-build"]
    assert settings["cmake"]["version"] == ">=3.25"
    assert settings["wheel"]["packages"] == ["python/polyfempy", "python/polyfem"]
    assert settings["build"]["targets"] == ["polyfempy"]
    assert settings["install"]["components"] == ["python"]
    assert settings["sdist"]["cmake"] is True
    defines = settings["cmake"]["define"]
    assert defines["POLYFEM_PORTABLE_BUILD"] is True
    for feature in ["SPECTRA", "AMGCL", "UMFPACK", "MPI", "HYPRE"]:
        assert defines[f"POLYSOLVE_WITH_{feature}"] is False


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "source tree"
    source.mkdir()
    shutil.copy(ROOT / "CMakeLists.txt", source)
    (source / "polyfem").mkdir()
    (source / "polyfem/CMakeLists.txt").touch()
    for name in PACKAGE_FILES:
        path = source / "python" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return source


def configure(source, *options, **env):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake is required to exercise source packaging")
    environ = os.environ.copy()
    environ.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)
    return subprocess.run(
        [cmake, "-S", str(source), "-B", str(source / "build"), "-DSKBUILD_STATE=sdist",
         f"-DPython_EXECUTABLE={sys.executable}", *options],
        env={**environ, **env}, capture_output=True, text=True, timeout=45,
    )


def test_pregenerated_archive_needs_no_generator_or_native_dependencies(source):
    result = configure(source, N_THREADS="2")
    assert result.returncode == 0, result.stdout + result.stderr


def test_conda_prefix_and_build_interpreter_are_preserved(source):
    prefix = source / "conda env"
    prefix.mkdir()
    probe = source / "probe.cmake"
    probe.write_text("""
function(check_build_paths)
    file(TO_CMAKE_PATH "$ENV{CONDA_PREFIX}" prefix)
    if(NOT prefix IN_LIST CMAKE_PREFIX_PATH)
        message(FATAL_ERROR "Conda prefix missing from search path")
    endif()
    if(NOT Python3_EXECUTABLE STREQUAL Python_EXECUTABLE)
        message(FATAL_ERROR "Different interpreters selected for Python bindings")
    endif()
endfunction()
cmake_language(DEFER CALL check_build_paths)
""", encoding="utf-8")
    result = configure(source, f"-DCMAKE_PROJECT_INCLUDE={probe}", CONDA_PREFIX=str(prefix))
    assert result.returncode == 0, result.stdout + result.stderr


def test_checkout_cannot_silently_package_stale_files(source):
    (source / "tools").mkdir()
    (source / "tools/generate_polyfem_api.py").touch()
    result = configure(source)
    assert result.returncode != 0
    assert "Missing python-from-jse" in result.stderr


@pytest.mark.parametrize("fail", [False, True])
def test_checkout_runs_generator_once_and_propagates_errors(source, fail):
    hook = source / "python-from-jse/tools/generate_with_overrides.py"
    hook.parent.mkdir(parents=True)
    hook.touch()
    target = "python/polyfempy/generated_api/generated_class.py"
    (source / target).unlink()
    script = source / "tools/generate_polyfem_api.py"
    script.parent.mkdir()
    script.write_text(
        "from pathlib import Path\n"
        "with open('calls', 'a') as f: f.write('X')\n"
        f"Path({target!r}).touch()\n"
        f"raise SystemExit({int(fail)})\n", encoding="utf-8",
    )
    result = configure(source)
    assert (source / "calls").read_text() == "X"
    assert (result.returncode != 0) == fail, result.stdout + result.stderr


@pytest.mark.parametrize("name", [
    "polyfem/CMakeLists.txt", "python/polyfempy/_model_builder.py",
    "python/polyfempy/generated_api/relationship_store.py",
    "python/polyfempy/generated_api/handle_methods.py",
    "python/polyfempy/generated_api/generated_api_manifest.json",
])
def test_incomplete_archive_fails_before_compilation(source, name):
    (source / name).unlink()
    result = configure(source)
    assert result.returncode != 0
    assert "Missing" in result.stderr


@pytest.mark.parametrize("workers", ["0", "-1", "many"])
def test_invalid_worker_count_has_clear_error(source, workers):
    result = configure(source, N_THREADS=workers)
    assert result.returncode != 0
    assert "N_THREADS must be a positive integer" in result.stderr
