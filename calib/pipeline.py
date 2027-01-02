"""Single-bag calibration with optional blind validation and target evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from importlib import import_module
import inspect
import json
from math import isfinite, sqrt
from pathlib import Path
from threading import Event, RLock
from time import perf_counter

import numpy as np
import yaml

from . import DEFAULT_IMU_FRAME, rig_metadata
from .rig_profile import get_active_profile
from ._calibration_runtime import (
    CalibrationCancelled, ReadOnlySourceError, checkpoint, default_workers, output_lock,
    resolve_artifact_root, writable_output,
)
from .base_link import run_base_link_calibration
from .calibrate_flat_ground import FRAMES, mat_to_pose, pose_to_mat
from .calibrate_four_lidars_joint import PAIRS, SENSORS, write_json, write_output
from .check_lidar_extrinsics import KIT, MAX_CONDITION
from .calibrate_four_lidars_joint import DEFAULT_FLAT_GROUND_WEIGHT
from .four_lidars import run_four_lidars_calibration

RIG = get_active_profile()


def _read_factory_tf(bag):
    from .extract_motion import add_static_transforms, messages, TransformGraph, apply_profile_priors

    edges = TransformGraph()
    for _, raw in messages(bag, ["/tf_static"]):
        add_static_transforms(edges, raw)
    edges.sources.update({edge: dict(source="recorded_tf_static", bag=str(bag)) for edge in edges})
    apply_profile_priors(edges)
    return edges


def _factory_geometry(bag, edges=None):
    """Resolve recorded/provided priors for --skip-base-link, never identity fallback."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu

    from .extract_motion import IMU, messages, resolve_tf

    imu_frame = DEFAULT_IMU_FRAME
    observed = False
    for _, raw in messages(bag, [IMU]):
        frame = deserialize_message(raw, Imu).header.frame_id
        if frame.strip():
            if observed and frame != imu_frame:
                raise ValueError("Recording contains inconsistent raw IMU frame IDs")
            imu_frame = frame
            observed = True
    if RIG.family != "aps1" and (not observed or imu_frame != RIG.imu_frame):
        raise ValueError("APS2 requires the actual selected front raw IMU frame; no legacy IMU fallback")

    if edges is None:
        edges = _read_factory_tf(bag)
    return (imu_frame, mat_to_pose(resolve_tf(edges, KIT, imu_frame)),
            mat_to_pose(resolve_tf(edges, "base_link", KIT)))


def _delivery_transforms(kit, base_pose, imu_frame, imu_pose, factory_edges):
    from .extract_motion import resolve_tf

    if set(kit) != set(FRAMES.values()):
        raise ValueError("LiDAR calibration must contain exactly the selected rig's four frames")
    if RIG.family != "aps1" and imu_frame != RIG.imu_frame:
        raise ValueError("IMU delivery frame differs from the selected rig")
    parents = [parent for parent, child in factory_edges if child == imu_frame]
    if len(parents) > 1:
        raise ValueError(f"Factory IMU frame {imu_frame} has multiple parents: {parents}")
    if not parents and RIG.family != "aps1":
        raise ValueError("IMU prior has no recorded/provided parent; cannot fabricate a calibration")
    imu_parent = parents[0] if parents else KIT
    if imu_parent != KIT:
        if imu_parent in kit:
            kit_from_parent = pose_to_mat(kit[imu_parent])
        else:
            # Replace factory mounts with the calibrated ones before resolving
            # intermediate frames in the remaining factory graph.
            edges = {(parent, child): pose for (parent, child), pose in factory_edges.items()
                     if child not in kit}
            edges.update({(KIT, frame): pose_to_mat(pose) for frame, pose in kit.items()})
            kit_from_parent = resolve_tf(edges, KIT, imu_parent)
        imu_pose = mat_to_pose(np.linalg.inv(kit_from_parent) @ pose_to_mat(imu_pose))

    transforms = {KIT: {frame: kit[frame] for frame in FRAMES.values()},
                  "base_link": {KIT: base_pose}}
    if imu_frame in transforms.get(imu_parent, {}):
        raise ValueError(f"Duplicate calibration transform: {imu_parent} <- {imu_frame}")
    transforms.setdefault(imu_parent, {})[imu_frame] = imu_pose

    _unique_tf_parents((parent, child) for parent, frames in transforms.items() for child in frames)
    return transforms, imu_parent


def _unique_tf_parents(edges):
    parents = {}
    for parent, child in edges:
        if child in parents:
            raise ValueError(f"Calibration frame {child} has multiple parents: {parents[child]}, {parent}")
        parents[child] = parent
    return parents


_TF_STATIC_SUFFIX = "_calibrated_tf_static.yaml"
_TF_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
_LIDAR_FRAMES = tuple(FRAMES[sensor] for sensor in SENSORS)
_GENERIC_BAG_PARENTS = {"data", "bags", "bag", "tmp", "temp", "outputs", "output", "recordings"}


def infer_vehicle_id(bag: Path, vehicle_id: str | None = None) -> str:
    """Choose a safe filename fragment for the vehicle's static TF YAML."""
    if not vehicle_id:
        bag = Path(bag).resolve()
        parent = bag.parent.name
        vehicle_id = parent if parent and parent.lower() not in _GENERIC_BAG_PARENTS else bag.name
    if (not vehicle_id or vehicle_id == "." or ".." in vehicle_id
            or any(char in '/\\<>:"|?*' or ord(char) < 32 for char in vehicle_id)
            or vehicle_id != vehicle_id.strip()):
        raise ValueError("vehicle_id must be a single filename fragment")
    return vehicle_id


def build_calibrated_tf_static(bag, calibrated_transforms, *, factory_edges=None):
    """Merge a delivery YAML's nested poses into the training bag's static TF graph."""
    if factory_edges is None:
        factory_edges = _read_factory_tf(Path(bag))
    if RIG.family != "aps1" and any(child in ("rslidar", "imu_link") for _, child in factory_edges):
        raise ValueError("APS2 recording contains a foreign APS1 top/IMU TF branch; review it explicitly")
    calibrated = {(parent, child): {field: float(pose[field]) for field in _TF_FIELDS}
                  for parent, frames in calibrated_transforms.items() for child, pose in frames.items()}
    replaced = _unique_tf_parents(calibrated)
    factory = {edge: matrix for edge, matrix in factory_edges.items() if edge[1] not in replaced}
    parents = _unique_tf_parents([*factory, *calibrated])
    # A bag can also contain separate static branches. Validate each for cycles.
    checked = set()
    for child in parents:
        branch = set()
        while child in parents and child not in checked:
            if child in branch:
                raise ValueError(f"Calibration TF contains a cycle at {child}")
            branch.add(child)
            child = parents[child]
        checked.update(branch)

    poses = {}
    for edge, matrix in factory.items():
        matrix = np.asarray(matrix)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid factory TF matrix for {edge}")
        poses[edge] = mat_to_pose(matrix)
    for edge, pose in calibrated.items():
        if not all(isfinite(value) for value in pose.values()):
            raise ValueError(f"Non-finite calibration transform for {edge}")
        poses[edge] = pose

    preserved = set(factory)
    anchor = (KIT, FRAMES[RIG.anchor])
    if anchor in factory_edges and anchor in calibrated and np.allclose(
            factory_edges[anchor], pose_to_mat(calibrated[anchor]), rtol=0, atol=1e-12):
        preserved.add(anchor)

    parent_order = ("base_link", KIT, FRAMES[RIG.anchor])
    tree, preserved_by_parent = {}, {}
    for parent, child in sorted(poses, key=lambda edge: (
            parent_order.index(edge[0]) if edge[0] in parent_order else len(parent_order),
            edge[0],
            _LIDAR_FRAMES.index(edge[1]) if edge[0] == KIT and edge[1] in _LIDAR_FRAMES else len(_LIDAR_FRAMES),
            edge[1])):
        tree.setdefault(parent, {})[child] = poses[parent, child]
        if (parent, child) in preserved:
            preserved_by_parent.setdefault(parent, []).append(child)
    return tree, preserved_by_parent


def _bag_display_path(bag):
    path = Path(bag).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    return str(path.relative_to(repo) if path.is_relative_to(repo) else path)


def format_calibrated_tf_static_yaml(vehicle_id, bag, tree, preserved_edges, *, holdout_bag=None,
                                     base_report=None, imu_parent=None, imu_frame=None) -> str:
    """Serialize the static TF tree with calibration provenance in YAML comments."""
    base_report = base_report or {}
    factory_base = base_report.get("status") in ("skipped", "prior_only")
    if factory_base:
        base_note = imu_note = ("using factory TF (skip_base_link)" if RIG.family == "aps1" else
                                "using recorded or measured profile priors; not dynamically calibrated")
    else:
        wheel = base_report.get("wheel_intrinsics", {})
        lag = wheel.get("wheel_offset_s", base_report.get("timing", {}).get("wheel_offset_s", "unavailable"))
        base_note = (f'{base_report.get("method", "base_link calibration")} '
                     f'(s_omega={wheel.get("s_omega", "unavailable")}, b_v={wheel.get("b_v", "unavailable")}, '
                     f's_v={wheel.get("s_v", "unavailable")}, lag={lag} s)')
        imu_note = ("IMU roll/pitch calibrated (x, y, z, yaw fixed to factory TF prior)"
                    if RIG.family == "aps1" else
                    "candidate IMU roll/pitch fit; x, y, z, yaw retained from the supplied device prior")
    lines = [
        f"# {vehicle_id} calibrated static TF extrinsics (Autoware /tf_static tree format).",
        "# Units: x, y, z in meters; roll, pitch, yaw in radians (intrinsic ZYX / extrinsic XYZ).",
        f"# Primary calibration bag: {_bag_display_path(bag)}",
    ]
    if holdout_bag:
        lines.append(f"# Cross-validated against: {_bag_display_path(holdout_bag)}")
    lines.extend([
        "#",
        "# Calibrated edges:",
        f"#   - base_link -> {KIT}: {base_note}",
        f"#   - {KIT} -> {', '.join(FRAMES[s] for s in SENSORS if s != RIG.anchor)}: "
        f"{6*(len(SENSORS)-1)}-DoF all-{len(PAIRS)}-pairs closed-loop joint calibration "
        f"({FRAMES[RIG.anchor]} fixed as anchor)",
    ])
    if imu_parent and imu_frame:
        lines.append(f"#   - {imu_parent} -> {imu_frame}: {imu_note}")
    lines.append("# Preserved factory /tf_static edges (not calibrated in this pipeline):"
                 if RIG.family == "aps1" else
                 "# Preserved recorded or supplied profile edges (not fitted in this pipeline):")
    for parent, children in preserved_edges.items():
        labels = [f"{child} (anchor)" if (parent, child) == (KIT, FRAMES[RIG.anchor]) else child
                  for child in children]
        lines.append(f"#   - {parent} -> {', '.join(labels)}")
    header = "\n".join(line.replace("\n", "\\n").replace("\r", "\\r") for line in lines)
    return header + "\n" + yaml.safe_dump(tree, sort_keys=False)


def _tf_static_artifact_paths(out, bag, vehicle_id, *, write_to_bag=True, candidate_only=False):
    filename = f"{vehicle_id}{_TF_STATIC_SUFFIX}".replace(".yaml", ".candidate.yaml") if candidate_only else f"{vehicle_id}{_TF_STATIC_SUFFIX}"
    paths = {"calibrated_tf_static": out / filename}
    writable_output(paths["calibrated_tf_static"])
    if write_to_bag:
        try:
            writable_output(bag)
            writable_output(bag / filename)
        except ReadOnlySourceError:
            pass
        else:
            paths["bag_calibrated_tf_static"] = bag / filename
    return paths


def export_calibrated_tf_static_from_report(report_path, *, output_dir=None, vehicle_id=None,
                                            write_to_bag=True) -> dict:
    """Backfill the whole-vehicle YAML from a report and its existing delivery YAML."""
    report_path = Path(report_path).expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    recorded = report.get("rig_profile")
    if recorded is not None and any(recorded.get(k) != v for k, v in RIG.identity().items()):
        raise ValueError("Calibration report belongs to a different rig/profile revision")
    if RIG.family != "aps1" and (recorded is None or not report.get("delivery_ready") or
                                not recorded.get("measurements_ready") or not RIG.measurements_ready):
        raise ValueError("APS2 full-vehicle export blocked: measured inputs/independent validation are pending")
    params = report["parameters"]
    bag = Path(params["bag"]).expanduser().resolve()
    vehicle_id = infer_vehicle_id(bag, vehicle_id or params.get("vehicle_id"))
    out = writable_output(output_dir if output_dir is not None else report_path.parent)

    delivery_yaml = report_path.with_name("sensor_kit_calibration.yaml")
    recorded = report.get("artifacts", {}).get("sensor_kit_calibration")
    if not delivery_yaml.is_file() and recorded:
        delivery_yaml = report_path.parent / Path(recorded).expanduser()
    transforms = yaml.safe_load(delivery_yaml.read_text(encoding="utf-8"))
    tree, preserved = build_calibrated_tf_static(bag, transforms)
    base = report["base_link"]
    imu_frame = base.get("imu_frame", DEFAULT_IMU_FRAME)
    imu_parent = report.get("imu_parent") or next(
        (parent for parent, frames in transforms.items() if imu_frame in frames), None)
    if params.get("skip_base_link"):
        base = {**base, "status": "skipped"}
    payload = format_calibrated_tf_static_yaml(
        vehicle_id, bag, tree, preserved, holdout_bag=params.get("holdout_bag"),
        base_report=base, imu_parent=imu_parent, imu_frame=imu_frame)
    paths = _tf_static_artifact_paths(out, bag, vehicle_id, write_to_bag=write_to_bag)
    with output_lock(out, name=".calibration_pipeline.lock"):
        for path in dict.fromkeys(paths.values()):
            write_output(path, payload)
    return {key: str(path) for key, path in paths.items()}


def _static_metrics(score):
    pairs = score["point_to_plane"]["pairs"]
    results = {}
    for name in ("tf_static", "calibrated"):
        stats = [pairs[f"{a}-{b}"][name]["overall"] for a, b in PAIRS if f"{a}-{b}" in pairs]
        count = sum(row["count"] for row in stats)
        rms = sqrt(sum(row["count"] * row["rms_mm"]**2 for row in stats if row["count"]) / count) if count else None
        supported = [(a, b) for a, b in PAIRS
                     if pairs.get(f"{a}-{b}", {}).get(name, {}).get("overall", {}).get("count", 0) > 0]
        results[name] = dict(point_to_plane_rms_mm=rms, matches=count,
                             supported_pairs=len(supported),
                             supported_pair_names=[f"{a}-{b}" for a, b in supported],
                             z_span_rms_cm=score["z_span_rms_cm"][name])
    return results


def _residual(row, metric):
    value = row.get(metric)
    if row.get("count", 1) > 0 and value is not None and isfinite(value) and value >= 0:
        return value


def _regressed(before, after):
    return after > before * 1.10 and after - before > 5


def _static_pair_alerts(score, scope):
    alerts = []
    for pair, values in score["point_to_plane"]["pairs"].items():
        old, new = (values[name]["overall"] for name in ("tf_static", "calibrated"))
        rms = _residual(new, "rms_mm")
        # Guard the RMS tail directly. For relative drift prefer the robust
        # median of absolute errors, falling back to RMS on older inputs.
        metric = "median_abs_mm"
        if any(_residual(row, metric) is None for row in (old, new)):
            metric = "rms_mm"
        before, after = _residual(old, metric), _residual(new, metric)
        high = rms is not None and rms > 65
        worse = before is not None and after is not None and _regressed(before, after)
        if high or worse:
            alerts.append(dict(scope=scope, pair=pair, rms_mm=rms, above_limit=high,
                               regressed=worse, metric=metric, before_mm=before, after_mm=after))
    return alerts


def _health_gate(lidars):
    train = lidars.get("sensor_health", dict(status="SKIPPED"))
    blind = (lidars.get("holdout") or {}).get("sensor_health")
    gate = dict(status=train["status"], train=train)
    if blind:
        gate["holdout"] = blind
        gate["status"] = max(train["status"], blind["status"], key=("SKIPPED", "PASS", "WARN").index)
    return gate


def _holdout_regression(scores):
    alerts = []
    checked = 0
    active_directions = {f"{a}<-{b}" for a, b in RIG.directions}
    for name, direction in scores.get("directions", {}).items():
        if RIG.family != "aps1" and name not in active_directions:
            continue
        residuals = direction["residuals"]
        for surface in ("overall", "structure", "ground"):
            old, new = (residuals.get(label, {}).get(surface, {}) for label in ("tf_static", "held_out"))
            before, after = _residual(old, "rms_mm"), _residual(new, "rms_mm")
            if before is None or after is None:
                continue
            checked += 1
            if _regressed(before, after):
                alerts.append(dict(direction=name, surface=surface, before_mm=before, after_mm=after,
                                   median_before_mm=_residual(old, "median_abs_mm"),
                                   median_after_mm=_residual(new, "median_abs_mm")))
    return dict(status="WARN" if alerts else "PASS" if checked else "SKIPPED",
                checked=checked, alerts=alerts)


def _consistency(lidars, scores):
    training = lidars["training"].get("training_point_to_plane", {})
    sources = [
        ("holdout", {p: [v.get("held_out", {})] for p, v in scores.get("pairs", {}).items()}),
        ("training", {f"{a}-{b}": [training.get(f"{a}<-{b}", {}), training.get(f"{b}<-{a}", {})]
                      for a, b in PAIRS}),
    ]
    for scope in ("all", "start_end"):
        pairs = lidars["static_self_check"][scope]["point_to_plane"]["pairs"]
        sources.append((scope, {p: [v["calibrated"]] for p, v in pairs.items()}))

    for source, pairs in sources:
        # Never mix metrics or recordings in a ratio. Training reports store
        # directions separately, so give the two directions equal weight.
        for metric in ("median_abs_mm", "rms_mm"):
            values = {}
            for pair, rows in pairs.items():
                residuals = [_residual(row.get("overall", {}), metric) for row in rows]
                if None not in residuals:
                    values[pair] = float(np.median(residuals))
            # Static scans often lack one non-overlapping pair.
            minimum = (5 if source in ("all", "start_end") else 6) if RIG.family == "aps1" else len(PAIRS)
            if len(values) < minimum:
                continue
            sensors = {}
            for sensor in SENSORS:
                related, others = [], []
                for pair, value in values.items():
                    (related if sensor in pair.split("-") else others).append(value)
                if not related or not others:
                    continue
                baseline = float(np.median(others))
                if baseline > 0:
                    ratio = float(np.median(related)) / baseline
                    sensors[sensor] = dict(ratio=ratio, high_risk=ratio > 1.8)
            if len(sensors) == len(SENSORS):
                alerts = [s for s, row in sensors.items() if row["ratio"] > 1.5]
                return dict(status="WARN" if alerts else "PASS", source=source, metric=metric,
                            pairs_mm=values, sensors=sensors, alerts=alerts)
    return dict(status="SKIPPED", reason="insufficient_pair_data")


def _static_gate(static):
    scopes = {scope: _static_metrics(static[scope]) for scope in ("start_end", "all")}
    issues = []
    if len(static["endpoint_roles"]) < 2:
        issues.append("Missing a sampled start or end stationary interval")
    for scope, candidates in scopes.items():
        factory, fitted = candidates["tf_static"], candidates["calibrated"]
        supported = [name.split("-") for name in fitted["supported_pair_names"]]
        reached = {SENSORS[0]}
        for _ in SENSORS[1:]:
            reached.update(sensor for pair in supported if reached.intersection(pair) for sensor in pair)
        minimum = 5 if RIG.family == "aps1" else len(PAIRS)
        if fitted["supported_pairs"] < minimum:
            label = "five" if RIG.family == "aps1" else str(minimum)+" active"
            issues.append(f"{scope}: fewer than {label} LiDAR pairs have shared point-to-plane matches")
        if reached != set(SENSORS):
            issues.append(f"{scope}: supported LiDAR pairs do not connect all four sensors")
        for metric in ("point_to_plane_rms_mm", "z_span_rms_cm"):
            if fitted[metric] is None or factory[metric] is None:
                issues.append(f"{scope}: missing {metric}")
            elif fitted[metric] > factory[metric]:
                baseline = "factory TF" if RIG.family == "aps1" else "the supplied measured prior"
                issues.append(f"{scope}: {metric} increased from {baseline}")
    alerts = [item for scope in scopes for item in _static_pair_alerts(static[scope], scope)]
    return dict(status="WARN" if issues or alerts else "PASS", pair_alerts=alerts,
                endpoint_roles=static["endpoint_roles"],
                metrics=scopes, issues=issues)


def _target_gate(target):
    status = str(target["status"]).upper()
    gate = dict(status=status if status in ("PASS", "WARN", "FAIL", "SKIPPED", "PENDING") else "WARN")
    summary = target.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    if "unique_pairs" in summary:
        gate["summary"] = summary
    if RIG.family == "aps1":
        return gate

    expected = {"-".join(sorted((a, b))) for a, b in PAIRS}

    def canonical(name):
        parts = name.split("-") if isinstance(name, str) else ()
        return "-".join(sorted(parts)) if len(parts) == 2 and len(set(parts)) == 2 else None

    covered, pair_statuses = set(), []
    segments = target.get("segments")
    if isinstance(segments, (list, tuple)):
        source = "calibrated_segment_observations"
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            candidate = segment.get("candidates", {}).get("calibrated", {})
            observations = (candidate.get("locked_native_planes", {}).get("pairs")
                            or candidate.get("free_reextract", {}).get("pairs", {}))
            for name, observation in observations.items():
                pair = canonical(name)
                if pair not in expected or not isinstance(observation, dict):
                    continue
                quality = str(observation.get("status", observation.get("quality", "PENDING"))).upper()
                pair_statuses.append("WARN" if quality == "WARNING" else quality)
                if observation.get("matched_planes") == 3:
                    covered.add(pair)
    elif segments is not None:
        source = "invalid_segment_observations"
    else:
        # Hooks may supply a summarized report, but an old bare PASS marker is
        # not proof that all configured physical pairs saw a trihedral target.
        source = "explicit_summary"
        named = summary.get("covered_pairs", ())
        if isinstance(named, (list, tuple)):
            covered = {canonical(name) for name in named} & expected

    missing = expected - covered
    summary_consistent = all(
        key not in summary or summary[key] == value for key, value in (
            ("possible_pairs", len(expected)), ("unique_pairs", len(covered)),
            ("missing_pairs", sorted(missing)), ("covered_pairs", sorted(covered))))
    if source == "explicit_summary":
        summary_consistent = summary_consistent and all(
            key in summary for key in ("possible_pairs", "unique_pairs", "missing_pairs", "covered_pairs"))
    complete = not missing and summary_consistent
    gate["coverage"] = dict(source=source, status="PASS" if complete else "PENDING",
                            possible_pairs=len(expected), unique_pairs=len(covered),
                            covered_pairs=sorted(covered), missing_pairs=sorted(missing),
                            summary_consistent=summary_consistent)
    if "FAIL" in pair_statuses:
        gate["status"] = "FAIL"
    elif gate["status"] != "FAIL" and "WARN" in pair_statuses:
        gate["status"] = "WARN"
    elif gate["status"] == "PASS" and (not complete or any(s != "PASS" for s in pair_statuses)):
        gate["status"] = "PENDING"
    if not complete:
        gate["reason"] = "All configured active pairs require observed three-plane target coverage"
    return gate


def _gates(lidars, base, target):
    train = lidars["training"]
    info = train["information"]
    condition = info["condition_number"]
    good_rank = info["rank"] == 18 and condition is not None and isfinite(condition)
    condition_status = "FAIL" if not good_rank else "WARN" if condition > MAX_CONDITION else "PASS"
    isolation = {"train": lidars["zero_leakage"]}
    if lidars["holdout"] is not None:
        isolation["holdout"] = lidars["holdout"]["zero_leakage"]
    scores = (lidars["holdout"] or {}).get("scores", {}).get("point_to_plane", {})
    gates = dict(
        zero_leakage=dict(status="PASS" if all(row["zero_leakage"] for row in isolation.values()) else "FAIL",
                          leak_counts={name: row["leak_count"] for name, row in isolation.items()}),
        four_lidars_convergence=dict(status="PASS" if train["converged"] else "FAIL", iterations=train["iterations"]),
        four_lidars_condition=dict(status=condition_status, rank=info["rank"], condition_number=condition,
                                   warn_above=MAX_CONDITION),
        sensor_health=_health_gate(lidars),
        per_lidar_consistency=_consistency(lidars, scores),
        holdout_regression=_holdout_regression(scores),
        static_self_check=_static_gate(lidars["static_self_check"]),
    )
    if base is None:
        gates["base_link_keyframes"] = dict(status="SKIPPED", reason="skip_base_link")
    else:
        counts = base["keyframes"]
        missing = [name for name in ("straight", "left_turn", "right_turn") if counts[name] == 0]
        status = "FAIL" if counts["total"] == 0 else "WARN" if missing else "PASS"
        gates["base_link_keyframes"] = dict(status=status, counts=counts, missing_directions=missing)
    gates["target_eval"] = _target_gate(target)
    return gates


def _evaluate_targets(hook, bag, *, skip, segments_path, lidar_extrinsics_yaml, output_dir,
                      suggested, progress_cb, cancel_check,
                      enable_mod4_desawtooth=True, artifacts_name="lidar_calib_artifacts"):
    if skip:
        return {"status": "skipped"}
    if hook is None:
        try:
            module = import_module(".target_eval", __package__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.target_eval":
                raise
        else:
            hook = getattr(module, "evaluate_targets", None)
    if hook is None:
        return {"status": "pending"}
    output_dir = writable_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(segments_path=segments_path, lidar_extrinsics_yaml=lidar_extrinsics_yaml,
                  output_dir=output_dir, suggested=suggested, progress_cb=progress_cb, cancel_check=cancel_check)
    try:
        sig = inspect.signature(hook)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_var_kw or "enable_mod4_desawtooth" in sig.parameters:
            kwargs["enable_mod4_desawtooth"] = enable_mod4_desawtooth
        if accepts_var_kw or "artifacts_name" in sig.parameters:
            kwargs["artifacts_name"] = artifacts_name
    except (TypeError, ValueError):
        pass
    result = hook(bag, **kwargs)
    if not isinstance(result, dict) or "status" not in result:
        raise ValueError("target_eval must return a result dictionary with a status")
    return result


def _scaled_progress(notify, start, end):
    return lambda stage, progress, message: notify(stage, start + (end - start) * progress, message)


def _run_overlapping_stages(run_base, run_target, progress_cb, cancel_check):
    stop = Event()
    callback_lock = RLock()
    fractions = [0., 0.]

    def cancelled():
        with callback_lock:
            return stop.is_set() or (cancel_check is not None and cancel_check())

    def progress(index, stage, fraction, message):
        with callback_lock:
            fractions[index] = max(fractions[index], fraction)
            overall = .60 + .30 * fractions[0] + .08 * fractions[1]
            checkpoint(progress_cb, cancelled, stage, overall, message)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="calibration") as pool:
        try:
            base = pool.submit(run_base, partial(progress, 0), cancelled)
            target = pool.submit(run_target, partial(progress, 1), cancelled)
            for future in as_completed((base, target)):
                future.result()
            return base.result(), target.result()
        finally:
            # Set this before the executor joins, including on KeyboardInterrupt.
            stop.set()


def run_calibration_pipeline(bag, *, output_dir=None, holdout_bag=None, suggested=None,
                             artifacts_name="lidar_calib_artifacts", workers=1,
                             rebuild_tracks=False, rebuild_patches=False, rebuild_motion=False,
                             buffer_s=0.0, skip_base_link=False, skip_target_eval=False,
                             enable_mod4_desawtooth=True, flat_ground_weight=DEFAULT_FLAT_GROUND_WEIGHT,
                             target_eval_fn=None, progress_cb=None, cancel_check=None, vehicle_id=None):
    """Return the quality report after publishing the unified YAML and JSON.

    Progress spans the full run and is reported as (stage, fraction, message).
    The optional target hook receives the training bag and keyword arguments
    segments_path, lidar_extrinsics_yaml, output_dir, suggested, progress_cb
    (stage-local fraction) and cancel_check, and returns a JSON-ready dict.
    Skipping base_link preserves the recorded/supplied IMU and base priors;
    APS2 then publishes candidate artifacts without a dynamic base fit.
    """
    start = perf_counter()
    notify = partial(checkpoint, progress_cb, cancel_check)
    notify("pipeline", 0.0, "Starting calibration")
    bag = Path(bag).resolve()
    vehicle_id = infer_vehicle_id(bag, vehicle_id)
    holdout_bag = Path(holdout_bag).resolve() if holdout_bag is not None else None
    suggested = Path(suggested).resolve() if suggested is not None else None
    out = writable_output(output_dir) if output_dir is not None else None
    root = resolve_artifact_root(bag, artifacts_name, output_dir=out)
    if out is None:
        out = writable_output(root / "delivery")
    tf_paths = _tf_static_artifact_paths(out, bag, vehicle_id) if RIG.family == "aps1" else None
    params = dict(bag=str(bag), vehicle_id=vehicle_id, holdout_bag=str(holdout_bag) if holdout_bag else None,
                  suggested=str(suggested) if suggested else None, output_dir=str(out),
                  artifacts_name=artifacts_name, workers=workers, rebuild_tracks=rebuild_tracks,
                  rebuild_patches=rebuild_patches, rebuild_motion=rebuild_motion, buffer_s=buffer_s,
                  skip_base_link=skip_base_link, skip_target_eval=skip_target_eval,
                  enable_mod4_desawtooth=enable_mod4_desawtooth, flat_ground_weight=flat_ground_weight,
                  target_eval_hook_supplied=target_eval_fn is not None,
                  rig_profile=RIG.identity())
    with output_lock(out, name=".calibration_pipeline.lock"):
        phase = perf_counter()
        lidars = run_four_lidars_calibration(
            bag, output_dir=out if output_dir is not None else None,
            holdout_bag=holdout_bag, suggested=suggested, artifacts_name=artifacts_name,
            workers=workers, rebuild_tracks=rebuild_tracks, rebuild_patches=rebuild_patches,
            buffer_s=buffer_s, flat_ground_weight=flat_ground_weight,
            progress_cb=_scaled_progress(notify, 0.0, 0.60), cancel_check=cancel_check,
            **({"strict_feedback": not skip_base_link} if RIG.family != "aps1" else {}))
        timings = {"four_lidars": perf_counter() - phase}
        relative = Path(lidars["calibrated_extrinsics_yaml"])
        lidar_yaml = relative.read_bytes()
        digest = sha256(lidar_yaml).hexdigest()
        if digest != lidars["lidar_extrinsics_sha256"]:
            raise RuntimeError("The LiDAR calibration output changed before base_link calibration")

        phase = perf_counter()
        factory_edges = _read_factory_tf(bag)
        factory_time = perf_counter() - phase

        def run_base(progress, cancelled):
            started = perf_counter()
            if skip_base_link:
                progress("base_link_skipped", 0., "Using recorded/provided IMU and base_link priors")
                result = None
                geometry = _factory_geometry(bag, factory_edges)
            else:
                result = run_base_link_calibration(
                    bag, relative, output_dir=writable_output(out / "base_link"), holdout_bag=holdout_bag,
                    rebuild_motion=rebuild_motion, workers=workers, progress_cb=progress, cancel_check=cancelled)
                if result["lidar_extrinsics_sha256"] != digest:
                    raise RuntimeError("base_link used a different LiDAR calibration output")
                geometry = (result.get("imu_frame", DEFAULT_IMU_FRAME),
                            result["imu_extrinsic"], result["candidate"])
            return result, geometry, factory_time + (perf_counter() - started)

        def run_target(progress, cancelled):
            progress("target_eval", 0., "Checking target evaluation availability")
            started = perf_counter()
            result = _evaluate_targets(
                target_eval_fn, bag, skip=skip_target_eval, segments_path=Path(lidars["segments_path"]),
                lidar_extrinsics_yaml=relative, output_dir=out / "target_eval", suggested=suggested,
                enable_mod4_desawtooth=enable_mod4_desawtooth, artifacts_name=artifacts_name,
                progress_cb=progress, cancel_check=cancelled)
            return result, perf_counter() - started

        if not skip_base_link and not skip_target_eval:
            base_phase, target_phase = _run_overlapping_stages(run_base, run_target, progress_cb, cancel_check)
        else:
            base_phase = run_base(_scaled_progress(notify, .60, .90), cancel_check)
            target_phase = run_target(_scaled_progress(notify, .90, .98), cancel_check)
        base, (imu_frame, imu_pose, base_pose), timings["base_link"] = base_phase
        target, timings["target_eval"] = target_phase
        notify("pipeline_finalize", 0.98, "Publishing the unified calibration and quality report")
        if sha256(relative.read_bytes()).hexdigest() != digest:
            raise RuntimeError("The LiDAR calibration output changed before publication")
        kit = yaml.safe_load(lidar_yaml)[KIT]
        transforms, imu_parent = _delivery_transforms(kit, base_pose, imu_frame, imu_pose, factory_edges)
        tree, preserved = build_calibrated_tf_static(bag, transforms, factory_edges=factory_edges)
        base_report = base or {"status": "skipped" if RIG.family == "aps1" else "prior_only", "imu_frame": imu_frame}
        tf_yaml = format_calibrated_tf_static_yaml(
            vehicle_id, bag, tree, preserved, holdout_bag=holdout_bag,
            base_report=base_report, imu_parent=imu_parent, imu_frame=imu_frame)

        gates = _gates(lidars, base, target)
        if RIG.family != "aps1":
            gates["measured_inputs"] = dict(status="PASS" if RIG.measurements_ready else "PENDING",
                                           missing=list(RIG.missing_measurements()))
            required_checks = 2*len(PAIRS)*3
            held_out = holdout_bag is not None and gates["holdout_regression"].get("checked", 0) >= required_checks
            gates["independent_validation"] = dict(status="PASS" if held_out else "PENDING",
                required_direction_surface_checks=required_checks,
                reason=None if held_out else "Independent holdout with all active pair directions/surfaces required")
            gates["base_prior_only"] = dict(status="PENDING" if skip_base_link else "PASS",
                                            reason="Base/IMU priors were preserved, not dynamically calibrated" if skip_base_link else None)
            required = ("zero_leakage", "four_lidars_convergence", "four_lidars_condition", "sensor_health",
                        "per_lidar_consistency", "holdout_regression", "static_self_check", "base_link_keyframes", "target_eval")
            missing_evidence = {name: gates[name]["status"] for name in required if gates[name]["status"] != "PASS"}
            gates["delivery_evidence"] = dict(status="PENDING" if missing_evidence else "PASS",
                                               incomplete=missing_evidence)
        statuses = {gate["status"] for gate in gates.values()}
        overall = ("FAIL" if "FAIL" in statuses else "PENDING" if RIG.family != "aps1" and "PENDING" in statuses
                   else "WARN" if "WARN" in statuses else "PASS")
        delivery_ready = RIG.family == "aps1" or (RIG.measurements_ready and holdout_bag is not None and
                         not skip_base_link and not statuses.intersection({"FAIL", "WARN", "PENDING"}))
        if tf_paths is None:
            tf_paths = _tf_static_artifact_paths(out, bag, vehicle_id, write_to_bag=delivery_ready,
                                                 candidate_only=not delivery_ready)
        yaml_path = out / ("sensor_kit_calibration.yaml" if delivery_ready else "sensor_kit_calibration.candidate.yaml")
        report_path = out / "calibration_report.json"
        artifacts = dict(sensor_kit_calibration=str(yaml_path), calibration_report=str(report_path),
                         four_lidars=lidars["artifacts"], target_eval=target.get("artifacts", {}),
                         **{key: str(path) for key, path in tf_paths.items()})
        if lidars["holdout"] is not None:
            artifacts["four_lidars_holdout"] = lidars["holdout"]["artifacts"]
        if base is not None:
            artifacts["base_link"] = base["artifacts"]
        timings["total"] = perf_counter() - start
        report = dict(schema_version=1, overall_status=overall, gates=gates, parameters=params, timings=timings,
                      rig_profile=rig_metadata(), delivery_ready=delivery_ready,
                      candidate_only=not delivery_ready, calibration_accepted=False, applied=False,
                      artifacts=artifacts, four_lidars=lidars,
                      base_link=base_report,
                      imu_parent=imu_parent,
                      transform_sources=dict(lidars="calibrated", imu_and_base=("tf_static" if RIG.family == "aps1" else "recorded_or_profile_prior") if base is None else "calibrated",
                          initial_mount_source="factory_tf_static" if RIG.family == "aps1" else "rig_profile_measured_initial"),
                      prior_provenance={f"{a}<-{b}": source for (a, b), source in getattr(factory_edges, "sources", {}).items()},
                      replaced_recorded_priors=getattr(factory_edges, "replaced_recorded", []),
                      target_eval=target)
        # Validate strict JSON before publishing the final deliverables.
        json.dumps(report, allow_nan=False)
        write_output(yaml_path, "# Extrinsics in meters and radians.\n" + yaml.safe_dump(transforms, sort_keys=False))
        for path in dict.fromkeys(tf_paths.values()):
            write_output(path, tf_yaml)
        write_json(report_path, report)
    if progress_cb is not None:
        progress_cb("pipeline_finalize", 1.0, "Calibration delivery published" if delivery_ready else
                    "Candidate calibration artifacts published; measured inputs/validation remain pending")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig-profile", default=argparse.SUPPRESS,
                        help="Rig selected before imports: aps1 (default), aps2, or measured profile YAML")
    parser.add_argument("bag", type=Path, help="Training ROS 2 MCAP bag directory")
    parser.add_argument("--output-dir", type=Path, help="Delivery directory (default: <bag>/<artifacts-name>/delivery)")
    parser.add_argument("--vehicle-id", help="Vehicle ID for the whole-vehicle static TF YAML")
    parser.add_argument("--holdout-bag", type=Path, help="Independent recording for blind validation")
    parser.add_argument("--suggested", type=Path, help="Comparison LiDAR transforms YAML")
    parser.add_argument("--artifacts-name", default="lidar_calib_artifacts", help="Calibration artifact folder in the bag")
    parser.add_argument("--workers", type=int, default=default_workers(), help="LiDAR preparation and optimization worker count (default: %(default)s)")
    parser.add_argument("--rebuild-tracks", action="store_true")
    parser.add_argument("--rebuild-patches", action="store_true")
    parser.add_argument("--rebuild-motion", action="store_true")
    parser.add_argument("--buffer-s", type=float, default=0.0, help="Seconds withheld on both sides of each stop")
    parser.add_argument("--skip-base-link", action="store_true",
                        help="Deliver the factory IMU and base_link transforms" if RIG.family == "aps1" else
                        "Keep supplied IMU/base priors and produce a relative-only candidate")
    parser.add_argument("--skip-target-eval", action="store_true")
    parser.add_argument("--mod4-desawtooth", dest="enable_mod4_desawtooth",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Enable in-memory Airy Mod-4 desawtooth compensation for target evaluation")
    parser.add_argument("--flat-ground-weight", type=float, default=DEFAULT_FLAT_GROUND_WEIGHT,
                        help=f"Weight for the {RIG.ground_reference}-referenced endpoint ground constraint (default: %(default)s)")
    parser.add_argument("--no-flat-ground-constraint", action="store_true",
                        help="Disable the endpoint ground constraint")
    args = parser.parse_args(argv)
    if hasattr(args, "rig_profile"):
        from .rig_profile import bootstrap_profile
        bootstrap_profile(["--rig-profile", args.rig_profile])
        del args.rig_profile
    if args.vehicle_id:
        try:
            infer_vehicle_id(args.bag, args.vehicle_id)
        except ValueError as exc:
            parser.error(str(exc))
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not isfinite(args.buffer_s) or args.buffer_s < 0:
        parser.error("--buffer-s must be finite and nonnegative")
    if not isfinite(args.flat_ground_weight) or args.flat_ground_weight < 0:
        parser.error("--flat-ground-weight must be finite and nonnegative")
    if args.no_flat_ground_constraint:
        args.flat_ground_weight = 0.0
    del args.no_flat_ground_constraint
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run_calibration_pipeline(**vars(args), progress_cb=lambda stage, progress, message:
                                          print(f"[{progress:6.1%}] {stage} | {message}", flush=True))
    except (CalibrationCancelled, KeyboardInterrupt):
        return 130
    print(f"{report['overall_status']} {report['artifacts']['calibration_report']}")
    if report["overall_status"] == "FAIL":
        return 1
    return 2 if RIG.family != "aps1" and not report.get("delivery_ready") else 0


if __name__ == "__main__":
    raise SystemExit(main())
