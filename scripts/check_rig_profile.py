#!/usr/bin/env python3
"""Validate rig configuration and list missing measurements without ROS or a vehicle."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calib.rig_profile import main

if __name__ == "__main__":
    raise SystemExit(main(["--check", *sys.argv[1:]]))
