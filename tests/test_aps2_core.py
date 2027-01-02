"""Synthetic geometry checks in fresh profile-selected processes; no ROS or vehicle."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class APS2CoreTests(unittest.TestCase):
    def run_profile(self, code, selection="aps2"):
        env = dict(os.environ, APS_CALIBRATION_PROFILE=str(selection),
                   PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get("PYTHONPATH", ""))
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sparse_cycle_recovers_all_18_dof_and_keeps_anchor(self):
        self.run_profile('''
            import numpy as np
            from scipy.spatial.transform import Rotation
            from calib import calibrate_four_lidars_joint as j
            from calib.align_relative_3d import apply_tf
            from calib.check_lidar_extrinsics import inverse, transform, MAX_CONDITION
            from calib.rig_profile import get_active_profile
            rig = get_active_profile()
            assert j.SENSORS == ("front", "left", "right", "rear")
            assert len(j.DIRECTIONS) == 8 and ("front", "rear") not in j.DIRECTIONS
            angles = [[.1, -.2, .05], [-.15, .3, 1.5], [.2, -.1, -1.6], [-.25, .12, 3.0]]
            xyz = [[.7, 0., .8], [0., .4, .7], [0., -.4, .75], [-.6, .02, .65]]
            truth = dict(zip(j.SENSORS, transform(Rotation.from_euler("xyz", angles).as_matrix(), np.array(xyz))))
            grid = np.linspace(-2., 2., 12)
            u, v = np.meshgrid(grid, grid); u = u.ravel(); v = v.ravel()
            plane = np.column_stack((u, v, np.full_like(u, 4.)))
            world = np.concatenate([np.roll(plane, axis, axis=1) for axis in range(3)])
            normals = np.repeat(np.eye(3)[[2, 0, 1]], len(plane), axis=0)
            native = {s: (apply_tf(world, inverse(m)), normals @ m[:3, :3]) for s, m in truth.items()}
            frames = {(a, b): [j.LocalFrame(*native[b], *native[a])] for a, b in j.DIRECTIONS}
            initial = {s: m.copy() for s, m in truth.items()}
            rng = np.random.default_rng(735)
            for sensor in j.VARIABLES:
                step = rng.uniform(-1, 1, 6) * [.024, .021, .019, .035, .032, .038]
                initial[sensor] = j.left_step(initial[sensor], step)
            fitted, report = j.refine(frames, initial)
            assert report["converged"] and report["information"]["rank"] == 18
            assert report["information"]["condition_number"] < MAX_CONDITION
            for sensor in j.SENSORS:
                np.testing.assert_allclose(fitted[sensor], truth[sensor], atol=1e-8)
            np.testing.assert_array_equal(fitted[rig.anchor], initial[rig.anchor])
            assert report["flat_ground_constraint"]["reference"] == "front"
            assert not rig.measurements_ready  # Synthetic recovery is not physical acceptance.
        ''')

    def test_missing_edges_insufficient_matches_and_ground_degeneracy_reject(self):
        self.run_profile('''
            import numpy as np
            from calib import calibrate_four_lidars_joint as j
            from calib.rig_profile import load_rig_profile
            from tempfile import TemporaryDirectory
            from pathlib import Path
            def rejected(action, text):
                try: action()
                except ValueError as error: assert text in str(error), str(error)
                else: raise AssertionError("Unobservable/unsupported data were accepted")
            grid = np.linspace(-2., 2., 21)
            x, y = np.meshgrid(grid, grid)
            floor = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
            normals = np.tile([0., 0., 1.], (len(floor), 1))
            frames = {(a, b): [j.LocalFrame(floor, normals, floor, normals)] for a, b in j.DIRECTIONS}
            mounts = {s: np.eye(4) for s in j.SENSORS}
            disconnected = {d: v for d, v in frames.items() if "rear" not in d}
            rejected(lambda: j.refine(disconnected, mounts), "directions mismatch")
            sparse = dict(frames)
            direction = j.DIRECTIONS[0]
            sparse[direction] = [j.LocalFrame(floor[:200], normals[:200], floor, normals)]
            rejected(lambda: j.normal_equations(sparse, mounts, .025), "minimum 250")
            ground = np.tile([[0., 0., 1., 0.]], (4, 1))[None, :, :]
            rejected(lambda: j.refine(frames, mounts, ground_constraints=[ground], flat_ground_weight=.6), "rank deficient")
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"disconnected.yaml"
                path.write_text("extends: aps2\\npairs: [[front, left], [front, right]]\\n")
                rejected(lambda: load_rig_profile(path), "disconnected")
        ''')

    def test_ground_uses_real_mount_axes_and_missing_measurements_block(self):
        self.run_profile('''
            import numpy as np
            from calib.check_lidar_extrinsics import native_ground
            try: native_ground(np.zeros((400, 3)), "rear")
            except ValueError as error: assert "measured initial mount" in str(error)
            else: raise AssertionError("Missing measurements silently used old vehicle ground")
        ''')
        with TemporaryDirectory() as tmp:
            profile = Path(tmp)/"synthetic-measurements.yaml"
            poses = "\n".join("  "+s+": {x: 0.2, y: -0.1, z: 0.8, roll: 1.2, pitch: -0.5, yaw: 3.0}"
                              for s in ("front", "left", "right", "rear"))
            profile.write_text("extends: aps2\nname: synthetic-ground-test\nreference_sensor: left\nground_reference: rear\nground_plane: [0, 0, 1, 0.4]\ninitial_mounts:\n"+poses+"\n")
            self.run_profile('''
                import numpy as np
                from calib.check_lidar_extrinsics import native_ground, inverse, static_mounts
                from calib.calibrate_flat_ground import pose_to_mat
                from calib.align_relative_3d import apply_tf
                from calib.rig_profile import get_active_profile
                from calib import calibrate_four_lidars_joint as joint
                from pathlib import Path
                from tempfile import TemporaryDirectory
                from unittest.mock import patch
                rig = get_active_profile()
                with TemporaryDirectory() as cache:
                    with patch("calib.check_lidar_extrinsics.bag_messages", side_effect=AssertionError("No TF publisher or bag TF required")):
                        seeds = static_mounts(Path("unused-raw-only-bag"), Path(cache)/"mounts.npz", "synthetic-profile-key")
                    for sensor in rig.sensors:
                        np.testing.assert_allclose(seeds[sensor], pose_to_mat(rig.initial_mounts[sensor]))
                angle = np.linspace(-np.pi, np.pi, 120, endpoint=False)
                radius = np.linspace(.8, 3.2, 12)
                a, r = np.meshgrid(angle, radius)
                world = np.column_stack((.2+r.ravel()*np.cos(a.ravel()), -.1+r.ravel()*np.sin(a.ravel()), np.full(a.size, -.4)))
                for sensor in rig.sensors:
                    mount = pose_to_mat(rig.initial_mounts[sensor])
                    points = apply_tf(world, inverse(mount))
                    actual = native_ground(points, sensor)
                    expected = np.array([0., 0., 1., .4]) @ mount
                    expected /= np.linalg.norm(expected[:3])
                    np.testing.assert_allclose(actual, expected, atol=1e-10)
                times = 1_000_000_000 + np.arange(20, dtype=np.int64)*100_000_000
                mounts = {s: pose_to_mat(rig.initial_mounts[s]) for s in rig.sensors}
                tracks = {s: {"times_ns": times, "ground_times_ns": times,
                              "planes": np.tile(np.array([0., 0., 1., .4]) @ mounts[s], (20, 1))}
                          for s in rig.sensors}
                velocities = {s: {i: (np.zeros(3), np.zeros(3)) for i in range(20)} for s in rig.sensors}
                groups = joint.static_groups(tracks, velocities)
                assert groups and rig.reference_sensor == "left" and rig.ground_reference == "rear"
                intervals = joint.extract_flat_ground_constraints(tracks, groups)
                matrix, gradient = joint.flat_ground_equations(mounts, intervals, .6)
                assert matrix.shape == (18, 18) and np.isfinite(matrix).all()
                np.testing.assert_allclose(gradient, 0., atol=1e-10)
                assert not rig.measurements_ready
            ''', profile)

    def test_all_four_airy_bias_paths_and_missing_rear_health_are_visible(self):
        self.run_profile('''
            import numpy as np
            from calib.channel_bias import AIRY_SENSORS, AIRY_TOPICS, apply_mod4_bias, bias_meters_by_sensor, estimate_mod4_from_points
            from calib.sensor_health import assess_health
            assert AIRY_SENSORS == ("front", "left", "right", "rear") and len(AIRY_TOPICS) == 4
            normal = np.array([.18, -.12, .976]); normal /= np.linalg.norm(normal)
            elevations = np.linspace(np.deg2rad(-48), np.deg2rad(-12), 96)
            azimuths = np.linspace(np.deg2rad(-75), np.deg2rad(75), 160)
            rows, channels = [], []
            for channel, elevation in enumerate(elevations):
                rays = np.column_stack((np.cos(elevation)*np.cos(azimuths), np.cos(elevation)*np.sin(azimuths), np.full(len(azimuths), np.sin(elevation))))
                denom = rays @ normal; rays = rays[np.abs(denom) > .36]; denom = denom[np.abs(denom) > .36]
                distance = -1.65/denom; keep = (distance > .6) & (distance < 5.5)
                rows.append(rays[keep]*distance[keep, None]); channels.append(np.full(keep.sum(), channel))
            clean = np.concatenate(rows); ch = np.concatenate(channels)
            ranges = np.linalg.norm(clean, axis=1)
            corrections = {}
            injected = {"front": [-12., -2., 6., 8.], "left": [-10., -4., 5., 9.], "right": [-9., -5., 3., 11.], "rear": [-8., -6., 5., 9.]}
            for sensor in AIRY_SENSORS:
                bias = np.array(injected[sensor])*.001
                measured = clean*((ranges+bias[ch%4])/ranges)[:, None]
                estimate = estimate_mod4_from_points(measured, ch)
                assert estimate["applied"], (sensor, estimate)
                np.testing.assert_allclose(estimate["applied_mod4_mm"], injected[sensor], atol=.5)
                corrections[sensor] = estimate
            mapped = bias_meters_by_sensor({"sensors": corrections})
            assert set(mapped) == set(AIRY_SENSORS) and np.any(mapped["rear"])
            for sensor, bias in mapped.items():
                measured = clean*((ranges+bias[ch%4])/ranges)[:, None]
                np.testing.assert_allclose(apply_mod4_bias(measured, ch, bias), clean, atol=1e-12)
            for bad in ([1., 2., 3.], [0., float("nan"), 0., 0.]):
                try: bias_meters_by_sensor({"sensors": {"rear": {"applied": True, "applied_mod4_mm": bad}}})
                except ValueError as error: assert "rear" in str(error)
                else: raise AssertionError("Invalid rear correction accepted")
            tables = {s: np.zeros(96) for s in AIRY_SENSORS}; tables["rear"] = np.full(96, np.nan)
            health = assess_health(tables, {s: None if s == "rear" else 0. for s in AIRY_SENSORS})
            assert health["status"] == "WARN" and health["missing_sensors"] == ["rear"]
        ''')

    def test_default_aps1_labels_edges_and_ground_behavior_remain(self):
        self.run_profile('''
            from itertools import permutations
            import numpy as np
            from calib import calibrate_four_lidars_joint as j
            from calib.channel_bias import AIRY_SENSORS
            from calib.check_lidar_extrinsics import native_ground
            assert j.SENSORS == ("front", "left", "right", "top")
            assert j.DIRECTIONS == tuple(permutations(j.SENSORS, 2))
            assert len(j.DIRECTIONS) == 12 and AIRY_SENSORS == ("front", "left", "right")
            x, y = np.meshgrid(np.linspace(.6, 2., 30), np.linspace(-1., 1., 30))
            leveled = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.75)))
            native = np.empty_like(leveled); native[:, [1, 2, 0]] = leveled
            np.testing.assert_allclose(native_ground(native, "front"), [1., 0., 0., .75], atol=1e-10)
        ''', "aps1")


if __name__ == "__main__":
    unittest.main()
