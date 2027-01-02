"""Rig identity and measured inputs, selected once before calibration imports.

APS1 remains the compatibility default. APS2 has no borrowed installation poses,
heights, vehicle dimensions or internal IMU transform. A profile is configuration,
not evidence that a calibration has been accepted on a physical vehicle.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path

import yaml

PROFILE_ENV = "APS_CALIBRATION_PROFILE"
GEOMETRY_KEYS = ("wheel_radius", "wheel_width", "wheel_base", "wheel_tread",
                 "front_overhang", "rear_overhang", "left_overhang", "right_overhang",
                 "vehicle_height")
POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


class _FrozenDict(dict):
    """JSON-compatible and spawn-pickleable read-only configuration."""
    def _deny(self, *args, **kwargs):
        raise TypeError("Rig configuration is immutable; select a new profile in a new process")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _deny

    def __reduce__(self):
        return (_FrozenDict, (dict(self),))

    def __deepcopy__(self, memo):
        return _FrozenDict({deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()})


# Profiles are read-only to the solver, but their measured poses remain ordinary
# mappings when written as YAML candidate/evidence files.
yaml.SafeDumper.add_representer(_FrozenDict, yaml.representer.SafeRepresenter.represent_dict)


def _freeze(value):
    if isinstance(value, dict):
        return _FrozenDict({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value):
    if isinstance(value, dict):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _pose(value):
    return isinstance(value, dict) and all(_finite(value.get(key)) for key in POSE_KEYS)


def _base_config(family):
    legacy = family == "aps1"
    sensors = ["front", "left", "right", "top" if legacy else "rear"]
    pairs = list(combinations(sensors, 2)) if legacy else [
        ("front", "left"), ("front", "right"), ("left", "rear"), ("right", "rear")]
    return {
        "schema_version": 1, "family": family, "name": family,
        "sensors": sensors, "anchor": "front",
        "reference_sensor": "top" if legacy else "front",
        "ground_reference": "top" if legacy else "front",
        "frames": {s: "rslidar" if s == "top" else "rslidar_airy_"+s for s in sensors},
        "topics": {"/sensing/lidar/"+s+"/pointcloud_raw_ex": s for s in sensors},
        "imu_topic": "/sensors/imu/data",
        "imu_frame": "imu_link" if legacy else "rslidar_airy_front_imu",
        "velocity_topic": "/vehicle/status/velocity_status",
        "pairs": [list(p) for p in pairs],
        "pair_status": "legacy" if legacy else "candidate_requires_observed_overlap",
        "airy_sensors": [s for s in sensors if s != "top"],
        "max_range_m": {s: 22.0 if s == "top" else 18.0 for s in sensors},
        "ground_range_m": {s: [1.5, 7.0] if s == "top" else [0.55, 3.5] for s in sensors},
        "ground_band_m": {s: 0.23 for s in sensors},
        "ground_plane": None, "initial_mounts": {s: None for s in sensors},
        "vehicle_geometry": {key: None for key in GEOMETRY_KEYS},
        "base_to_kit": None, "imu_to_lidar": None,
        "measurement_status": "legacy_factory_inputs" if legacy else "pending_measurements",
        "measurement_evidence": None,
        "target_height_range_m": [1.0, 2.0] if legacy else None,
    }


def _merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


@dataclass(frozen=True)
class RigProfile:
    name: str
    family: str
    sensors: tuple[str, ...]
    anchor: str
    reference_sensor: str
    ground_reference: str
    frames: dict
    topics: dict
    imu_topic: str
    imu_frame: str
    velocity_topic: str
    pairs: tuple[tuple[str, str], ...]
    directions: tuple[tuple[str, str], ...]
    airy_sensors: tuple[str, ...]
    max_range_m: dict
    ground_range_m: dict
    ground_band_m: dict
    initial_mounts: dict
    ground_plane: tuple[float, ...] | None
    vehicle_geometry: dict
    base_to_kit: dict | None
    imu_to_lidar: dict | None
    measurement_status: str
    measurement_evidence: str | None
    target_height_range_m: tuple[float, float] | None
    pair_status: str
    _configuration: dict

    def __post_init__(self):
        for key in ("frames", "topics", "max_range_m", "ground_range_m", "ground_band_m",
                    "initial_mounts", "vehicle_geometry", "base_to_kit", "imu_to_lidar", "_configuration"):
            object.__setattr__(self, key, _freeze(getattr(self, key)))

    @property
    def reference_lidar(self):
        return self.reference_sensor

    @property
    def lo_reference(self):
        return self.reference_sensor

    @property
    def reference(self):
        return self.reference_sensor

    @property
    def fingerprint(self):
        return sha256(json.dumps(self._configuration, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()

    def identity(self):
        return {"name": self.name, "sha256": self.fingerprint}

    def to_dict(self):
        return _thaw(self._configuration)

    def missing_measurements(self):
        if self.family == "aps1" and self.measurement_status == "legacy_factory_inputs":
            return ()  # Existing APS1 delivery and factory-prior checks still apply.
        missing = []
        if self.measurement_status != "provided":
            missing.append("measurement_status must be provided after real measurements")
        if not self.measurement_evidence:
            missing.append("measurement_evidence is missing")
        for key in GEOMETRY_KEYS:
            value = self.vehicle_geometry.get(key)
            if not _finite(value) or value < 0 or (key in GEOMETRY_KEYS[:4]+("vehicle_height",) and value <= 0):
                missing.append("vehicle_geometry."+key+" is missing or invalid")
        for sensor in self.sensors:
            if not _pose(self.initial_mounts.get(sensor)):
                missing.append("initial_mounts."+sensor+" needs a measured/CAD initial pose")
        if not _pose(self.base_to_kit):
            missing.append("base_to_kit needs a measured/CAD initial pose")
        if not _pose(self.imu_to_lidar):
            missing.append("imu_to_lidar needs this device's verified factory transform")
        if self.ground_plane is None:
            missing.append("ground_plane in sensor_kit_base_link is missing")
        return tuple(missing)

    @property
    def measurements_ready(self):
        return not self.missing_measurements()

    def require_measurements(self, stage="delivery"):
        missing = self.missing_measurements()
        if missing:
            raise ValueError(f"{self.name}: {stage} blocked; " + "; ".join(missing))


def _make_profile(config):
    if config.get("schema_version") != 1 or config.get("family") not in ("aps1", "aps2"):
        raise ValueError("Rig profile requires schema_version: 1 and family aps1/aps2")
    if not isinstance(config.get("name"), str) or not config["name"].strip():
        raise ValueError("Rig profile name must be a nonempty string")
    for key in ("imu_topic", "velocity_topic"):
        if not isinstance(config.get(key), str) or not config[key].startswith("/"):
            raise ValueError(key+" must be an absolute ROS topic")
    if not isinstance(config.get("imu_frame"), str) or not config["imu_frame"].strip():
        raise ValueError("imu_frame is required")
    sensors = tuple(config["sensors"])
    expected = {"front", "left", "right", "top" if config["family"] == "aps1" else "rear"}
    if len(sensors) != 4 or set(sensors) != expected or sensors[0] != config["anchor"]:
        raise ValueError("Rig requires four unique physical sensors with the anchor first; no top/rear alias")
    if config["anchor"] != "front":
        raise ValueError("This solver uses a fixed front anchor; reference_sensor and ground_reference are independently configurable")
    if config["reference_sensor"] not in sensors or config["ground_reference"] not in sensors:
        raise ValueError("Reference sensors must belong to this rig")
    frames = dict(config["frames"]); topics = dict(config["topics"])
    if set(frames) != set(sensors) or len(set(frames.values())) != 4 or not all(isinstance(v, str) and v for v in frames.values()):
        raise ValueError("Rig frames must uniquely name all four sensors")
    if set(topics.values()) != set(sensors) or len(topics) != 4 or not all(isinstance(v, str) and v.startswith("/") for v in topics):
        raise ValueError("Rig topics must map four absolute raw topics to physical sensors")
    order = {s: i for i, s in enumerate(sensors)}
    selected = set()
    for pair in config["pairs"]:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(s not in order for s in pair) or pair[0] == pair[1]:
            raise ValueError("Invalid rig matching pair")
        canonical = tuple(sorted(pair, key=order.__getitem__))
        if canonical in selected:
            raise ValueError("Duplicate undirected rig pair")
        selected.add(canonical)
    pairs = tuple(p for p in combinations(sensors, 2) if p in selected)
    reached = {config["anchor"]}
    while True:
        more = reached | {b for a, b in pairs if a in reached} | {a for a, b in pairs if b in reached}
        if more == reached:
            break
        reached = more
    if reached != set(sensors):
        raise ValueError("Configured rig pair graph is disconnected")
    airy = tuple(config["airy_sensors"])
    if len(airy) != len(set(airy)) or not set(airy).issubset(sensors) or (config["family"] == "aps2" and set(airy) != set(sensors)):
        raise ValueError("APS2 requires Airy processing for every physical LiDAR")
    for key in ("max_range_m", "ground_range_m", "ground_band_m", "initial_mounts"):
        if set(config[key]) != set(sensors):
            raise ValueError(key+" must cover exactly the rig sensors")
    for s in sensors:
        if not _finite(config["max_range_m"][s]) or config["max_range_m"][s] <= 0:
            raise ValueError("Invalid max_range_m for "+s)
        r = config["ground_range_m"][s]
        if not isinstance(r, (list, tuple)) or len(r) != 2 or not all(_finite(v) for v in r) or not 0 <= r[0] < r[1]:
            raise ValueError("Invalid ground_range_m for "+s)
        if not _finite(config["ground_band_m"][s]) or config["ground_band_m"][s] <= 0:
            raise ValueError("Invalid ground_band_m for "+s)
        if config["initial_mounts"][s] is not None and not _pose(config["initial_mounts"][s]):
            raise ValueError("Initial mount must be null or a finite six-axis pose: "+s)
    plane = config.get("ground_plane")
    if plane is not None:
        if not isinstance(plane, (list, tuple)) or len(plane) != 4 or not all(_finite(v) for v in plane) or sum(v*v for v in plane[:3]) < 1e-12:
            raise ValueError("ground_plane must be finite [nx, ny, nz, d] in kit coordinates")
        norm = math.sqrt(sum(v*v for v in plane[:3])); plane = tuple(v/norm for v in plane)
    for key in ("base_to_kit", "imu_to_lidar"):
        if config.get(key) is not None and not _pose(config[key]):
            raise ValueError(key+" must be null or a finite six-axis pose")
    heights = config.get("target_height_range_m")
    if heights is not None and (not isinstance(heights, (tuple, list)) or len(heights) != 2 or not all(_finite(v) for v in heights) or not 0 <= heights[0] < heights[1]):
        raise ValueError("Invalid target_height_range_m")
    canonical = deepcopy(config); canonical["pairs"] = [list(p) for p in pairs]
    canonical["ground_plane"] = list(plane) if plane is not None else None
    return RigProfile(config["name"], config["family"], sensors, config["anchor"], config["reference_sensor"],
                      config["ground_reference"], frames, topics, config["imu_topic"], config["imu_frame"],
                      config["velocity_topic"], pairs, tuple(d for a, b in pairs for d in ((a, b), (b, a))),
                      airy, deepcopy(config["max_range_m"]), {s: tuple(config["ground_range_m"][s]) for s in sensors},
                      deepcopy(config["ground_band_m"]), deepcopy(config["initial_mounts"]), plane,
                      deepcopy(config["vehicle_geometry"]), deepcopy(config["base_to_kit"]), deepcopy(config["imu_to_lidar"]),
                      config["measurement_status"], config.get("measurement_evidence"),
                      tuple(heights) if heights is not None else None, config["pair_status"], canonical)


def load_rig_profile(selection=None):
    selection = str(selection or "aps1")
    aliases = {"aps1": "aps1", "aps2": "aps2", "aps2-four-airy": "aps2"}
    if selection in aliases:
        return _make_profile(_base_config(aliases[selection]))
    path = Path(selection).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        override = yaml.safe_load(stream)
    if not isinstance(override, dict):
        raise ValueError("Rig YAML must be a mapping")
    family = override.pop("extends", override.get("family", "aps2"))
    if family not in ("aps1", "aps2"):
        raise ValueError("Rig extends must be aps1 or aps2")
    unknown = set(override)-set(_base_config(family))
    if unknown:
        raise ValueError("Unknown rig profile keys: "+", ".join(sorted(unknown)))
    return _make_profile(_merge(_base_config(family), override))


@lru_cache(maxsize=1)
def get_active_profile():
    selection = os.environ.get(PROFILE_ENV, "aps1")
    profile = load_rig_profile(selection)
    if selection not in ("aps1", "aps2", "aps2-four-airy"):
        # Spawned workers may change their working directory before importing.
        os.environ[PROFILE_ENV] = str(Path(selection).expanduser().resolve())
    return profile


def bootstrap_profile(argv):
    """Consume the global flag before modules freeze their sensor constants."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--rig-profile")
    args, remaining = parser.parse_known_args(list(argv))
    if args.rig_profile:
        choice = args.rig_profile
        if choice not in ("aps1", "aps2", "aps2-four-airy"):
            choice = str(Path(choice).expanduser().resolve())
        selected = load_rig_profile(choice)  # Validate before changing environment.
        if get_active_profile.cache_info().currsize and selected.fingerprint != get_active_profile().fingerprint:
            raise RuntimeError("Select the rig before importing calibration modules; restart to change rigs")
        os.environ[PROFILE_ENV] = choice
    return remaining


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check profile and list missing measured inputs; no ROS or solve")
    args = parser.parse_args(argv)
    profile = get_active_profile()
    print(json.dumps({"rig": profile.identity(), "sensors": profile.sensors, "pairs": profile.pairs,
                      "reference_sensor": profile.reference_sensor, "measurements_ready": profile.measurements_ready,
                      "missing_measurements": profile.missing_measurements(), "calibration_accepted": False}, indent=2))
    return 2 if args.check and not profile.measurements_ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
