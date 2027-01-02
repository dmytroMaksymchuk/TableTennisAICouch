"""eval/baseline/refit.py with the ball-flight process pool capped at 2 workers (RAM on the shared laptop).

usage: same arguments as eval/baseline/refit.py
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from motion3d import flightpool  # noqa: E402

flightpool._workers = lambda: 2
script = str(Path(__file__).resolve().parents[1] / "baseline" / "refit.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
