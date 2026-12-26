import inspect
import json
import shutil
import subprocess
import sys
import unittest
from enum import Enum
from pathlib import Path
from typing import get_overloads, get_type_hints

import pyentrp
from pyentrp import compositions

TESTS = Path(__file__).resolve().parent
PROJECT = TESTS.parent
PYRIGHT = shutil.which("pyright", path=str(Path(sys.executable).parent)) or shutil.which("pyright") or ""


class TestTyping(unittest.TestCase):
    def test_package_is_marked_as_typed(self):
        """Ship the PEP 561 marker so type checkers use the annotations."""
        self.assertTrue((Path(pyentrp.__file__).parent / "py.typed").is_file())

    def check_hints(self, name, func):
        for variant in [func, *get_overloads(func)]:
            with self.subTest(name=name, signature=inspect.signature(variant)):
                resolved = get_type_hints(variant)
                self.assertIn("return", resolved)
                for parameter in inspect.signature(variant).parameters:
                    if parameter not in ("self", "cls"):
                        self.assertIn(parameter, resolved)

    def test_compositions_are_fully_annotated(self):
        for name in compositions.__all__:
            self.check_hints(name, getattr(compositions, name))

    def test_public_functions_are_fully_annotated(self):
        """Resolve annotations for functions, constructors, methods and properties."""
        for name in pyentrp.__all__:
            obj = getattr(pyentrp, name)
            if not inspect.isclass(obj):
                self.check_hints(name, obj)
                continue
            get_type_hints(obj)
            # exceptions and enums have the constructors of their base class
            if issubclass(obj, (BaseException, Enum)):
                continue
            for attr, member in inspect.getmembers(obj):
                if attr.startswith("_") and attr not in {"__init__", "__call__"}:
                    continue
                method = member.fget if isinstance(member, property) else member
                # the __init__ of a Protocol comes from the typing module
                if (inspect.isfunction(method) or inspect.ismethod(method)) and method.__module__ != "typing":
                    self.check_hints(f"{name}.{attr}", method)


@unittest.skipIf(not PYRIGHT, "pyright is not installed")
class TestTypeChecker(unittest.TestCase):
    """A type checker accepts the documented usage and reports each mistake on its own line."""

    def reported_lines(self, path: Path) -> list[int]:
        """Return the lines of a file with a diagnostic, checked with the settings of the project."""
        command = [PYRIGHT, "--project", str(PROJECT / "pyproject.toml")]
        command += ["--pythonpath", sys.executable, "--outputjson", str(path)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertTrue(result.stdout, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["summary"]["filesAnalyzed"], 1, report["summary"])
        # pyright counts lines from 0
        return sorted({diagnostic["range"]["start"]["line"] + 1 for diagnostic in report["generalDiagnostics"]})

    def test_valid_usage_has_no_diagnostics(self):
        """Accept the calls of tests/typing/usage_ok.py."""
        self.assertEqual(self.reported_lines(TESTS / "typing" / "usage_ok.py"), [])

    def test_each_mistake_is_reported_on_its_line(self):
        """Report every line of tests/typing/usage_errors.py marked `# error`, and no other."""
        path = TESTS / "typing" / "usage_errors.py"
        marked = [n for n, line in enumerate(path.read_text().splitlines(), 1) if line.endswith("# error")]
        self.assertEqual(self.reported_lines(path), marked)


if __name__ == "__main__":
    unittest.main()
