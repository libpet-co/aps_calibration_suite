"""Extract time-stamped odometry and ground observations from an APS MCAP bag."""
import argparse
import json
from hashlib import sha256
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu, PointCloud2
from tf2_msgs.msg import TFMessage
from autoware_vehicle_msgs.msg import VelocityReport
from scipy.spatial.transform import Rotation

from .align_relative_3d import (apply_tf, deskew_points, extract_planar_patches,
                                point_pool, register, unpack_timed_pc2)
from .calibrate_flat_ground import SENSORS, TOPICS, FRAMES, VEL_TOPIC, fit_ground_plane, pose_to_mat
from .check_lidar_extrinsics import KIT, bag_messages as messages, check_skipped_scans, inverse, transform
from .rig_profile import get_active_profile
from . import rig_metadata

RIG = get_active_profile()
IMU = RIG.imu_topic
VEL_TOPIC = RIG.velocity_topic
REFERENCE = RIG.reference_sensor


class TransformGraph(dict):
    """A TF graph with explicit per-edge provenance, without fabricated identity edges."""
    def __init__(self, *args, sources=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sources = dict(sources or {})
        self.replaced_recorded = []


def apply_profile_priors(edges, imu_frame=None):
    """Use authoritative provided APS2 initials in an offline candidate graph."""
    if RIG.family == "aps1":
        return edges
    if any(RIG.initial_mounts[s] is None for s in SENSORS):
        raise ValueError("APS2 needs all four real measured/CAD LiDAR initial poses")
    candidates = [("base_link", KIT, RIG.base_to_kit)]
    candidates += [(KIT, FRAMES[s], RIG.initial_mounts[s]) for s in SENSORS]
    candidates += [(FRAMES["front"], imu_frame or RIG.imu_frame, RIG.imu_to_lidar)]
    for parent, child, pose in candidates:
        if pose is None:
            continue
        for edge in [edge for edge in edges if edge[1] == child]:
            old = edges.pop(edge)
            if isinstance(edges, TransformGraph):
                edges.replaced_recorded.append(dict(parent=edge[0], child=edge[1], matrix=old.tolist(),
                                                     source=edges.sources.pop(edge, None)))
        edges[parent, child] = pose_to_mat(pose)
        if isinstance(edges, TransformGraph):
            edges.sources[parent, child] = dict(source="rig_profile_measured_initial",
                measurement_evidence=RIG.measurement_evidence, physical_acceptance=False, **RIG.identity())
    return edges


def require_velocity_report_source(bag):
    """APS2 dynamic fitting accepts feedback VelocityReport, never a command/IMU proxy."""
    if RIG.family == "aps1":
        return
    metadata = yaml.safe_load((Path(bag)/"metadata.yaml").read_text())
    entries = metadata["rosbag2_bagfile_information"].get("topics_with_message_count", [])
    matches = [entry for entry in entries if entry.get("topic_metadata", {}).get("name") == VEL_TOPIC]
    if (len(matches) != 1 or matches[0]["topic_metadata"].get("type") !=
            "autoware_vehicle_msgs/msg/VelocityReport" or matches[0].get("message_count", 0) < 10):
        raise ValueError(f"Dynamic base calibration requires real VelocityReport feedback on {VEL_TOPIC}")


class MotionData(NamedTuple):
    wheels: np.ndarray
    gyro: np.ndarray
    edges: dict[tuple[str, str], np.ndarray]
    imu_frame: str
    imu_prior: np.ndarray


def add_static_transforms(edges, data):
    for edge in deserialize_message(data, TFMessage).transforms:
        key = edge.header.frame_id, edge.child_frame_id
        q, p = edge.transform.rotation, edge.transform.translation
        mat = transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                        np.array([p.x, p.y, p.z]))
        if key in edges and not np.allclose(mat, edges[key], atol=1e-7, rtol=0):
            raise ValueError(f"冲突的 TF {key}")
        edges[key] = mat


def resolve_tf(edges, parent, child):
    """Resolve T_{parent <- child} and check consistency in the reachable TF graph."""
    graph = defaultdict(list)
    for (src, dst), mat in edges.items():
        graph[src].append((dst, mat))
        graph[dst].append((src, inverse(mat)))

    poses = {parent: np.eye(4)}
    pending = deque([parent])
    conflict = None
    while pending:
        src = pending.popleft()
        for dst, edge in graph[src]:
            pose = poses[src] @ edge
            if dst not in poses:
                poses[dst] = pose
                pending.append(dst)
            elif not np.allclose(poses[dst], pose, atol=1e-7, rtol=0):
                conflict = (src, dst)
    if child not in poses:
        raise ValueError(f"TF 不可达：{parent} <- {child}")
    if conflict is not None:
        raise ValueError(f"TF 存在冲突路径：{parent} <- {child}，不一致的边 {conflict}")
    return poses[child]


def _kit_gyro(gyro, imu_prior):
    return np.column_stack((gyro[:, 0], gyro[:, 1:4] @ imu_prior[:3, :3].T))


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _sanitize_time_series(values, *, max_glitch_ratio=0.005, max_backstep_s=0.02):
    """Allow rare sub-20ms driver/UDP timestamp reorderings while rejecting real corruption."""
    if len(values) < 10 or not np.isfinite(values).all():
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    dt = np.diff(values[:, 0])
    if np.all(dt > 0):
        return values
    bad = dt <= 0
    if bad.mean() > max_glitch_ratio or dt.min() < -max_backstep_s:
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    ordered = values[np.argsort(values[:, 0], kind="mergesort")]
    keep = np.r_[True, np.diff(ordered[:, 0]) > 0]
    cleaned = ordered[keep]
    if len(cleaned) < 10:
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    return cleaned


def motion_data(bag, raw=False):
    require_velocity_report_source(bag)
    wheels, gyro, edges = [], [], TransformGraph()
    imu_frame = None
    for topic, data in messages(bag, [VEL_TOPIC, IMU, "/tf_static"]):
        if topic == VEL_TOPIC:
            msg = deserialize_message(data, VelocityReport)
            wheels.append([stamp(msg.header), msg.longitudinal_velocity,
                           msg.lateral_velocity if RIG.family != "aps1" else 0., msg.heading_rate])
        elif topic == IMU:
            msg = deserialize_message(data, Imu)
            frame = msg.header.frame_id
            if not frame.strip():
                raise ValueError(f"{IMU} 的 IMU frame_id 为空")
            if imu_frame is not None and frame != imu_frame:
                raise ValueError(f"{IMU} 的 IMU frame_id 不一致：{imu_frame!r} 与 {frame!r}")
            imu_frame = frame
            if RIG.family != "aps1" and frame != RIG.imu_frame:
                raise ValueError(f"IMU frame {frame!r} does not match selected rig {RIG.imu_frame!r}")
            a = msg.angular_velocity
            f = msg.linear_acceleration
            gyro.append([stamp(msg.header), a.x, a.y, a.z, f.x, f.y, f.z])
        else:
            add_static_transforms(edges, data)
    wheels = _sanitize_time_series(np.asarray(wheels))
    gyro = _sanitize_time_series(np.asarray(gyro))
    if RIG.family != "aps1" and np.max(np.diff(wheels[:, 0])) > 0.3:
        raise ValueError("VelocityReport feedback gap exceeds 300 ms; no interpolation across absent feedback")
    if RIG.family != "aps1" and (wheels[0, 0] <= 0 or gyro[0, 0] <= 0):
        raise ValueError("Dynamic calibration requires nonzero feedback/IMU timestamps")
    if np.max(np.diff(gyro[:, 0])) > 0.1:
        raise ValueError("IMU 数据间隔超过 100 ms")
    edges.sources.update({edge: dict(source="recorded_tf_static", bag=str(bag)) for edge in edges})
    apply_profile_priors(edges, imu_frame)
    imu_prior = resolve_tf(edges, KIT, imu_frame)
    return MotionData(wheels, gyro if raw else _kit_gyro(gyro, imu_prior),
                      edges, imu_frame, imu_prior)


def extract(bag, output, relative, pure=False, workers=1):
    with point_pool(workers) as pool:
        _extract(bag, output, relative, pure, workers, pool)


def _extract(bag, output, relative, pure, workers, pool):
    if pure and relative is None:
        raise ValueError("独立标定需要四雷达相对外参")
    wheels, gyro, edges, imu_frame, imu_prior = motion_data(bag, raw=True)
    if not isinstance(edges, TransformGraph):
        edges = TransformGraph(edges, sources=getattr(edges, "sources", {}))
    scans, scan_sizes, local = [], [], []
    prev_omega = np.zeros(3)
    old = resolve_tf(edges, "base_link", KIT)
    if relative is not None:
        overrides = yaml.safe_load(relative.read_text())[KIT]
        edges.update({(KIT, frame): pose_to_mat(overrides[frame]) for frame in FRAMES.values()})
        edges.sources.update({(KIT, frame): dict(source="calibrated_relative_yaml",
                                               path=str(relative.resolve()),
                                               sha256=sha256(relative.read_bytes()).hexdigest())
                              for frame in FRAMES.values()})
    mounts = {s: edges[KIT, frame] for s, frame in FRAMES.items()}
    if not all(np.isfinite(m).all() for m in mounts.values()):
        raise ValueError("雷达外参有非有限值")
    if relative is not None:
        imu_prior = resolve_tf(edges, KIT, imu_frame)
    if not pure:
        gyro = _kit_gyro(gyro, imu_prior)
    print(bag.name, len(wheels), "wheel", len(gyro), "imu", flush=True)
    origin = wheels[0, 0]
    ground = {s: [] for s in FRAMES}
    last = dict.fromkeys(FRAMES, -np.inf)
    previous = None
    velocity = np.zeros(3)
    track, quality = [], []
    pose = np.eye(4)
    last_scan = -np.inf
    totals = Counter()
    skipped = {sensor: Counter() for sensor in SENSORS}
    valid_raw = Counter()
    decoded_raw = Counter()
    first_raw = {}
    last_raw = dict.fromkeys(SENSORS, -np.inf)
    for topic, data in messages(bag, list(TOPICS)):
        s = TOPICS[topic]
        msg = deserialize_message(data, PointCloud2)
        if msg.header.frame_id != FRAMES[s]:
            raise ValueError(f"{s} 点云 frame 不匹配")
        totals[s] += 1
        scan_stamp = stamp(msg.header)
        if scan_stamp == 0:
            skipped[s]["zero_stamp"] += 1
            continue
        if RIG.family != "aps1" and scan_stamp <= last_raw[s]:
            skipped[s]["non_increasing"] += 1
            continue
        t = scan_stamp + 0.05
        if s == REFERENCE and t <= last_scan:
            skipped[s]["non_increasing"] += 1
            continue
        if not pure and (t < max(gyro[0, 0], wheels[0, 0]) or t > min(gyro[-1, 0], wheels[-1, 0])):
            continue
        sample = t - last[s] >= 0.48
        use_scan = s == REFERENCE and (pure or t - last_scan >= 0.18)
        if RIG.family == "aps1" and not (sample or use_scan):
            continue
        try:
            points, offsets = unpack_timed_pc2(msg, RIG.max_range_m[s])
        except ValueError:
            skipped[s]["bad_points"] += 1
            continue
        if not len(points):
            skipped[s]["empty_points"] += 1
            continue
        # A malformed sample must not consume its timestamp: a later valid
        # record at that same timestamp may still supply the selected scan.
        last_raw[s] = scan_stamp
        first_raw.setdefault(s, scan_stamp)
        valid_raw[s] += 1
        decoded_raw[s] += 1
        if not (sample or use_scan):
            continue
        if sample:
            last[s] = t
            w = np.interp(t, wheels[:, 0], wheels[:, 3])
            if abs(w) < 0.08:
                pts = apply_tf(points, old @ mounts[s])
                limits = RIG.ground_range_m[s]
                plane = fit_ground_plane(pts, *limits)
                if plane and plane[3] < 0.9 and plane[4] >= 300:
                    ground[s].append([t - origin, *plane[:3]])
        if not use_scan:
            continue
        dt = t - last_scan
        if previous is not None and not 0 < dt <= 0.32:
            raise ValueError(f"顶雷达帧间断 {dt:.3f} s" if RIG.family == "aps1" else
                             f"{REFERENCE} reference LiDAR gap {dt:.3f} s")
        k = mounts[REFERENCE]
        if pure:
            scans.append(np.column_stack((points, offsets)).astype('f4'))
            scan_sizes.append(len(points))
            omega = prev_omega
        else:
            omega = np.array([np.interp(t, gyro[:, 0], row) for row in gyro[:, 1:].T]) @ k[:3, :3]
        scan = deskew_points(points, offsets, omega, velocity)
        current = extract_planar_patches(scan, workers, pool=pool)
        if previous is not None:
            guess = np.eye(4)
            guess[:3, :3] = Rotation.from_rotvec(0.5 * (prev_omega + omega) * dt).as_matrix()
            guess[:3, 3] = velocity * dt
            if pure:
                # Express the recent local map in the last scan's frame.
                inv = np.linalg.inv(pose)
                refs = [(inv @ frame, p, n) for frame, (p, n) in local]
                previous = (np.vstack([apply_tf(p, m) for m, p, n in refs]),
                            np.vstack([n @ m[:3, :3].T for m, p, n in refs]))
            delta, count, error = register(previous, current, guess, workers=workers, pool=pool)
            if pure:
                omega = Rotation.from_matrix(delta[:3, :3]).as_rotvec() / dt
            velocity = delta[:3, 3] / dt
            if np.linalg.norm(velocity) > 2.0 or error > 0.05:
                raise ValueError(f"{REFERENCE} reference LiDAR registration failure t={t-origin:.2f}s, median={error:.4f}m")
            quality.append([count, error])
            pose = pose @ delta
        if pure:
            local = local[-2:] + [(pose, current)]
        last_scan, previous, prev_omega = t, current, omega
        track.append([t - origin, *pose.ravel()])
        if len(track) % 100 == 0:
            print(REFERENCE+" poses", len(track), "t", round(t-origin, 1), flush=True)

    gated_sensors = SENSORS if RIG.family != "aps1" else (REFERENCE,)
    for sensor in gated_sensors:
        if not totals[sensor] or not valid_raw[sensor] or not decoded_raw[sensor]:
            raise ValueError(f"Selected rig requires fresh raw input from all four LiDARs: missing {sensor}")
        check_skipped_scans(bag, sensor, skipped[sensor], totals[sensor])
    if len(track) < 15:
        raise ValueError(f"{REFERENCE} reference LiDAR has insufficient valid poses")
    if RIG.family != "aps1" and (track[0][0]+origin < wheels[0, 0] or track[-1][0]+origin > wheels[-1, 0]):
        raise ValueError("Real VelocityReport feedback does not cover the reference trajectory")
    for sensor in (gated_sensors if RIG.family != "aps1" else ()):
        if first_raw[sensor] > track[0][0]+origin+0.15 or last_raw[sensor]+0.15 < track[-1][0]+origin:
            raise ValueError(f"{sensor} raw timestamps do not cover the reference trajectory")
    wheels[:, 0] -= origin
    gyro[:, 0] -= origin
    output.parent.mkdir(parents=True, exist_ok=True)
    print("ground", {s: len(rows) for s, rows in ground.items()}, "ICP median mm",
          np.median(quality, axis=0)[1]*1000, flush=True)
    if pure:
        np.savez(output.with_suffix(".scans.npz"), points=np.concatenate(scans), sizes=scan_sizes)
    profile_evidence = {} if RIG.family == "aps1" else dict(
        prior_provenance_json=json.dumps({f"{a}<-{b}": source for (a, b), source in edges.sources.items()}, sort_keys=True),
        replaced_recorded_priors_json=json.dumps(edges.replaced_recorded, sort_keys=True),
        raw_gate_json=json.dumps(dict(total=dict(totals), decoded=dict(decoded_raw)), sort_keys=True))
    np.savez(output, imu_frame=imu_frame, imu_prior=imu_prior, mode="lo" if pure else "assisted",
             rig_identity_json=json.dumps(RIG.identity(), sort_keys=True),
             rig_profile_json=json.dumps(rig_metadata(), sort_keys=True),
             reference_sensor=REFERENCE, sensors=np.asarray(SENSORS),
             velocity_feedback_json=json.dumps(dict(topic=VEL_TOPIC,
                 message_type="autoware_vehicle_msgs/msg/VelocityReport", source="recorded_feedback",
                 samples=len(wheels), max_gap_s=float(np.max(np.diff(wheels[:, 0])))), sort_keys=True),
             old=old, track=track, quality=quality, wheels=wheels, gyro=gyro,
             mounts=[mounts[s] for s in SENSORS], bag=str(bag.resolve()), start=origin,
             source=str(relative.resolve()) if relative else "tf_static", **profile_evidence, **ground)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path, help="本机中间结果 .npz")
    parser.add_argument("--relative", type=Path, help="可选的四雷达相对外参 YAML")
    parser.add_argument("--pure", action="store_true", help="纯雷达局部地图配准并缓存原始 IMU 与点云")
    args = parser.parse_args()
    extract(args.bag, args.output, args.relative, args.pure)
