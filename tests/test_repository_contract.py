"""Check small modules and the core's one-way dependency boundary."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_python_modules_have_focused_size():
    oversized = [
        (str(p.relative_to(ROOT)), len(p.read_text().splitlines()))
        for directory in ["src", "recipes", "packages", "data_tools", "tests"]
        for p in (ROOT / directory).rglob("*.py")
        if len(p.read_text().splitlines()) >= 500
    ]
    assert not oversized, oversized


def test_core_only_imports_torch_and_standard_library():
    import sys

    allowed = sys.stdlib_module_names | {"torch", "witness"}
    for path in (ROOT / "src" / "witness").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in allowed for alias in node.names), path.name
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in allowed, (path.name, node.module)


def test_distribution_exposes_only_the_torch_core():
    import tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = config["project"]
    assert project["name"] == "witness-torch"
    assert [dep.split(">=")[0] for dep in project["dependencies"]] == ["torch"]
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/witness"]
