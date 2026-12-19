"""Reusable neutral IEF reaction work for a fixed geometry and electrostatic source."""
import json
from pathlib import Path
from libsolvent import DielectricSweep

def read_dielectric_sweep(path):
    """Load a prepared neutral IEF response; subsequent queries need only epsilon."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "SolventKernals.neutral-ief.v1":
        raise ValueError("Expected SolventKernals.neutral-ief.v1")
    r = data["response"]
    n = len(r["z"])
    if len(r["H"]) != n or any(len(row) != n for row in r["H"]):
        raise ValueError("Invalid reduced dielectric matrix shape")
    return DielectricSweep([x for row in r["H"] for x in row], r["z"], r["h"], r["conductor"])
