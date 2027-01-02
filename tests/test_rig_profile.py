"""Rig selection, cache isolation and unmeasured APS2 delivery boundaries."""
from copy import deepcopy
import json
import pickle
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

from calib.rig_profile import load_rig_profile


class RigProfileTest(unittest.TestCase):
    def write_profile(self, changes):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)/"rig.yaml"
        path.write_text(yaml.safe_dump({"extends": "aps2", **changes}), encoding="utf-8")
        return path

    def test_existing_aps1_profile_remains_default(self):
        rig = load_rig_profile()
        self.assertEqual(rig.sensors, ("front", "left", "right", "top"))
        self.assertEqual(rig.reference_sensor, "top")
        self.assertEqual(len(rig.directions), 12)
        self.assertTrue(rig.measurements_ready)

    def test_aps2_is_a_real_four_airy_ring_with_no_borrowed_geometry(self):
        rig = load_rig_profile("aps2")
        self.assertEqual(rig.sensors, ("front", "left", "right", "rear"))
        self.assertEqual(set(rig.airy_sensors), set(rig.sensors))
        self.assertEqual(rig.frames["rear"], "rslidar_airy_rear")
        self.assertEqual(rig.reference_sensor, "front")
        self.assertEqual(len(rig.pairs), 4)
        self.assertEqual(len(set(rig.directions)), 8)
        self.assertNotIn(("front", "rear"), rig.pairs)
        self.assertIsNone(rig.ground_plane)
        self.assertTrue(all(v is None for v in rig.initial_mounts.values()))
        self.assertFalse(rig.measurements_ready)
        with self.assertRaisesRegex(ValueError, "blocked"):
            rig.require_measurements()

    def test_pair_order_is_canonical_and_disconnected_graph_fails(self):
        path = self.write_profile({"pairs": [["left", "front"], ["rear", "left"], ["rear", "right"]]})
        rig = load_rig_profile(path)
        self.assertEqual(rig.pairs, (("front", "left"), ("left", "rear"), ("right", "rear")))
        path = self.write_profile({"pairs": [["front", "left"], ["right", "rear"]]})
        with self.assertRaisesRegex(ValueError, "disconnected"):
            load_rig_profile(path)

    def test_duplicate_or_aliased_hardware_does_not_pass(self):
        for changes in ({"pairs": [["front", "left"], ["left", "front"]]},
                        {"sensors": ["front", "left", "right", "top"]},
                        {"sensors": ["left", "front", "right", "rear"], "anchor": "left"},
                        {"airy_sensors": ["front", "left", "right"]},
                        {"frames": {"rear": "rslidar_airy_front"}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_rig_profile(self.write_profile(changes))

    def test_measurements_and_pair_changes_invalidate_cached_identity(self):
        rig = load_rig_profile("aps2")
        for changes in ({"pairs": [["front", "left"], ["left", "rear"], ["right", "rear"]]},
                        {"initial_mounts": {"rear": dict(x=-1., y=0., z=.6, roll=0., pitch=0., yaw=3.14)}},
                        {"ground_plane": [0., 0., 1., 1.]},
                        {"imu_topic": "/front/imu_raw"}):
            alternate = load_rig_profile(self.write_profile(changes))
            self.assertNotEqual(rig.fingerprint, alternate.fingerprint)
        self.assertEqual(load_rig_profile("aps2").fingerprint,
                         load_rig_profile(Path(__file__).resolve().parents[1]/"configs/rigs/aps2-four-airy.yaml").fingerprint)

    def test_provided_status_alone_cannot_unlock_missing_dimensions(self):
        rig = load_rig_profile(self.write_profile({"measurement_status": "provided", "measurement_evidence": "field notes"}))
        self.assertFalse(rig.measurements_ready)
        self.assertTrue(any("vehicle_geometry" in item for item in rig.missing_measurements()))

    def test_configuration_is_immutable_but_spawn_serializable(self):
        rig = load_rig_profile("aps2")
        with self.assertRaises(TypeError):
            rig.max_range_m["rear"] = 1
        cloned = pickle.loads(pickle.dumps(rig))
        self.assertEqual(cloned.identity(), rig.identity())
        changed = cloned.to_dict()
        changed["max_range_m"]["rear"] = 1
        self.assertEqual(cloned.max_range_m["rear"], 18)
        self.assertEqual(yaml.safe_load(yaml.safe_dump(cloned.initial_mounts)),
                         dict.fromkeys(cloned.sensors))

    def test_invalid_ground_and_pose_inputs_are_rejected(self):
        for changes in ({"ground_plane": [0., 0., 0., 1.]},
                        {"ground_plane": [float("nan"), 0., 1., 0.]},
                        {"initial_mounts": {"rear": {"x": 0}}},
                        {"unrecognized_geometry_guess": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_rig_profile(self.write_profile(changes))

    def test_cli_selects_before_module_constants_and_blocks_unmeasured_check(self):
        root = Path(__file__).resolve().parents[1]
        code = ("import json; from calib.rig_profile import get_active_profile; "
                "print(json.dumps(get_active_profile().identity())); "
                "assert get_active_profile().sensors[-1]=='rear'")
        run = subprocess.run([sys.executable, "-c", code, "--rig-profile", "aps2"], cwd=root,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["name"], "aps2")
        run = subprocess.run([sys.executable, "-m", "calib.rig_profile", "--rig-profile", "aps2", "--check"],
                             cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 2, run.stderr)
        result = json.loads(run.stdout)
        self.assertFalse(result["measurements_ready"])
        self.assertFalse(result["calibration_accepted"])


if __name__ == "__main__":
    unittest.main()
