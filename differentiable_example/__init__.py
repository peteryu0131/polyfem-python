"""Keep the original module and python -m entry points for the example submodule."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "examples" / "differentiable_example")]
