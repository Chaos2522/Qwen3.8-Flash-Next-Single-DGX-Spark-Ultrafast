"""Run tedinoue's issue #30 regression tests on CPU during the image build."""
from pathlib import Path
from runpy import run_path

tests = run_path(str(Path("tests/unit/test_think_close.py")))
for name, test in tests.items():
    if name.startswith("test_"):
        test()

print("0029-think-close: ok")
