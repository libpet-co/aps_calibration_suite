"""Profile-isolated UI/target/RViz/V05 regressions; no ROS process or vehicle."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from tempfile import TemporaryDirectory
import shutil
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RigViewTests(unittest.TestCase):
    def run_profile(self, code, profile='aps2'):
        env = os.environ.copy()
        env['APS_CALIBRATION_PROFILE'] = profile
        env.pop('APS_CALIBRATION_TARGET_TEMPLATES', None)
        result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_aps2_roles_graph_and_unknown_target_geometry(self):
        self.run_profile('''
            import numpy as np
            from calib import target_eval as target
            from tempfile import TemporaryDirectory
            from pathlib import Path
            import json
            from gui import state
            from v05.lidar_cube_core import ALL_SIDES, AccumulationRequest
            assert set(ALL_SIDES) == {'front','left','right','rear'}
            assert 'top' not in target.FRAMES and len(state.VISIBLE_PAIRS) == 4
            assert state.rig_review()['candidate_only']
            assert 'rear' in AccumulationRequest('', '', np.array([[0,1]]*3)).active_sides()
            coverage = target.target_coverage([{'candidates': {'calibrated': {'locked_native_planes': {'pairs': {
                'left-front': {'status':'PASS','matched_planes':3},
                'front-right': {'status':'PASS','matched_planes':3},
                'rear-left': {'status':'PASS','matched_planes':3},
                'right-rear': {'status':'PASS','matched_planes':3}}}}}}])
            assert coverage['unique_pairs'] == coverage['possible_pairs'] == 4
            assert not coverage['missing_pairs']
            pairs = {a+'-'+b:dict(status='PASS', matched_planes=3) for a,b in target.PAIRS}
            full = dict(status='PASS', candidates={'calibrated':{'locked_native_planes':{'pairs':pairs}}})
            assert target.target_report_status([full], 'PASS') == 'PASS'
            partial_pairs = dict(pairs)
            partial_pairs.pop('right-rear')
            partial = dict(status='PASS', candidates={'calibrated':{'locked_native_planes':{'pairs':partial_pairs}}})
            assert target.target_report_status([partial], 'PASS') == 'PENDING'
            first = next(iter(pairs))
            pairs[first]['status'] = 'WARN'
            assert target.target_report_status([full], 'PASS') == 'WARN'
            pairs[first]['status'] = 'FAIL'
            assert target.target_report_status([full], 'PASS') == 'FAIL'
            pairs[first]['status'] = 'PASS'
            pairs[first].pop('matched_planes')
            assert target.target_report_status([full], 'PASS') == 'PENDING', 'implicit matched_planes=3 is APS1 only'
            mounts = {s: np.eye(4) for s in ALL_SIDES}
            result = target.evaluate_segment_target({}, {'calibrated':mounts})
            assert result['status'] == 'SKIPPED'
            assert result['reason'] == 'measured_geometry_or_manual_roi_required'
            manual = target.evaluate_segment_target({}, {'calibrated':mounts}, roi_override=[[1,2],[1,2],[1,2]])
            assert manual['roi']['source'] == 'manual'
            try:
                target.locate_target_roi({})
            except ValueError as error:
                assert 'ROI' in str(error) or '高度' in str(error)
            else:
                raise AssertionError('unknown geometry must not use APS1 auto ROI')
            with TemporaryDirectory() as directory:
                directory = Path(directory)
                legacy = directory/'roi_overrides.json'
                legacy.write_text(json.dumps({'old':dict(x_min=0,x_max=1)}))
                assert target.load_roi_overrides(directory) == {}, 'legacy unbound ROI must not be auto-reused'
                saved = target.save_roi_override(directory,'new',[[1,2],[2,3],[3,4]])
                assert saved != legacy and legacy.exists()
                document = json.loads(saved.read_text())
                assert document['rig_profile'] == target.PROFILE.identity()
                assert target.load_roi_overrides(directory)['new']['x_min'] == 1
                document['rig_profile']['sha256'] = 'wrong'
                saved.write_text(json.dumps(document))
                try: target.load_roi_overrides(directory)
                except ValueError: pass
                else: raise AssertionError('mismatched rig ROI must be rejected')
        ''')

    def test_v05_requires_exact_rig_bound_measured_template(self):
        self.run_profile('''
            import numpy as np
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from calib.rig_profile import get_active_profile
            from v05.rig_templates import load_target_template, target_template_path, LEGACY_TEMPLATES
            from v05.v02_batch import SLOTS, sides_for, slot_from_name
            from v05.lidar_cube_processing import evaluate_metrics
            from v05.lidar_cube_joint import LABEL
            from v05.v03_guidance import RADAR
            rig = get_active_profile()
            assert all('top' not in sides_for(slot) for slot in SLOTS)
            assert 'rear' in sides_for(SLOTS[0])
            assert slot_from_name('front_left_rear A') == 'front_left_rear_A'
            metrics = evaluate_metrics({s:np.empty((0,3)) for s in ('front','left','rear')}, {},
                                       calibration_sides=('front','left','rear'))
            assert 'rear' in metrics['calibration_sides'] and 'top' not in metrics['calibration_sides']
            assert LABEL['rear'] == RADAR['rear'] == '后'
            for path in (None, LEGACY_TEMPLATES):
                try: target_template_path(path)
                except ValueError: pass
                else: raise AssertionError('legacy template must be rejected')
            with TemporaryDirectory() as directory:
                file = Path(directory)/'measured.npz'
                arrays = {SLOTS[0]+'_box':np.array([[0,0,0],[1,1,1]]), SLOTS[0]+'_faces':np.zeros((3,4,3))}
                np.savez(file, **arrays)
                try: load_target_template(SLOTS[0], file)
                except ValueError: pass
                else: raise AssertionError('unbound template must be rejected')
                np.savez(file, **arrays, rig_profile_name=rig.name,
                         rig_profile_fingerprint=rig.fingerprint, initialization_kind='measured')
                box, faces = load_target_template(SLOTS[0], file)
                assert box.shape == (2,3) and faces.shape == (3,4,3)
        ''')

    def test_candidate_export_and_profile_bound_scenes(self):
        self.run_profile('''
            import json, numpy as np
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from unittest.mock import patch
            from gui import state
            from v05.v02_scene import Scene
            rig = state.PROFILE
            report = {'overall_status':'PENDING','delivery_ready':False,
                      'rig_profile':dict(rig.identity(), measurements_ready=False),
                      '_gui': {'calibration_yaml':b'sensor_kit_base_link: {}\\n'}}
            with TemporaryDirectory() as directory:
                with patch.object(state, '_html_report', lambda report: 'candidate'):
                    exported = state.export_delivery_bundle(report, directory)
                files = {p.name for p in Path(directory).iterdir()}
                assert files == {'sensor_kit_calibration.candidate.yaml',
                                 'calibration_report.candidate.json','calibration_report.candidate.html'}
                result = json.loads(Path(exported['calibration_report']).read_text())
                assert result['export_scope'] == 'candidate_only' and not result['delivery_ready']
                scene = Path(directory)/'legacy.npz'
                Scene({'front':np.empty((0,3))}, {'frames':{'front':'old'}}).save(scene)
                try: Scene.read(scene)
                except ValueError: pass
                else: raise AssertionError('unbound APS1 scene must be rejected by APS2')
        ''')

    def test_rviz_rear_layer_and_missing_body_do_not_guess_dimensions(self):
        self.run_profile('''
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from scripts.rviz.rig_view import body_bounds, measured_profile_edges, write_view_config, sensor_frame
            assert body_bounds() is None
            assert measured_profile_edges() == {}
            assert sensor_frame('rear','rslidar_airy_rear') == 'rslidar_airy_rear'
            for incorrect in ('rslidar', 'rslidar_airy_top', ''):
                try: sensor_frame('rear',incorrect)
                except ValueError: pass
                else: raise AssertionError('rear must not be relabeled top or inferred from an empty frame')
            with TemporaryDirectory() as directory:
                output = write_view_config('scripts/rviz/aps_offline_ab.rviz', Path(directory)/'rig.rviz')
                text = output.read_text()
                assert 'raw_voxel/rear/pointcloud' in text
                assert 'raw_voxel/top/pointcloud' not in text
                assert 'Sensor_Footprint_Not_Vehicle_Geometry' in text
        ''')

    def test_aps1_legacy_defaults_are_retained(self):
        self.run_profile('''
            from gui import state
            from calib.target_eval import HEIGHT_BAND_M
            from v05.rig_templates import target_template_path, LEGACY_TEMPLATES
            from v05.v02_batch import SLOTS, sides_for
            assert 'top' in state.SENSORS and 'rear' not in state.SENSORS
            assert len(state.VISIBLE_PAIRS) == 5
            assert HEIGHT_BAND_M == (1.0,2.0)
            assert target_template_path() == LEGACY_TEMPLATES
            assert SLOTS[0] == 'FLT_F3d' and sides_for(SLOTS[0]) == ('front','left','top')
        ''', 'aps1')

    def test_aps2_cli_refuses_missing_rear_before_ros_initialization(self):
        self.run_profile('''
            import numpy as np
            from contextlib import ExitStack
            from pathlib import Path
            from types import SimpleNamespace
            from unittest.mock import patch
            from scripts.rviz import offline_ab_rviz as ab
            clouds = {s:np.empty((0,3),dtype=np.float32) for s in ab.SENSORS}
            frames = dict(ab.PROFILE.frames)
            old = {('base_link','sensor_kit_base_link'):np.eye(4)}
            old.update({('sensor_kit_base_link',frame):np.eye(4) for frame in frames.values()})
            new = {key:value for key,value in old.items() if key[1] != frames['rear']}
            args = SimpleNamespace(play=False, bag=None, snapshot=Path('fixture.npz'),old_yaml=None,
                                   new_yaml=Path('missing-rear.yaml'), save_snapshot=None, time=1.,frames=1,
                                   initial='new',rate=1.)
            with patch.object(ab,'load_static_snapshot',return_value=(clouds,frames,old,'fixture')), \\
                 patch.object(ab,'load_tf_tree_from_yaml',return_value=new), \\
                 patch.object(ab.rclpy,'init') as initialize, ExitStack() as stack:
                try: ab.run(args,None,stack)
                except ValueError as error: assert 'rear' in str(error)
                else: raise AssertionError('incomplete APS1 NEW tree must be refused in APS2 CLI')
                initialize.assert_not_called()
        ''')

    def test_measured_body_limits_do_not_double_count_tire_width(self):
        self.run_profile('''
            import numpy as np
            import json
            from dataclasses import replace
            from itertools import combinations
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from unittest.mock import patch
            from calib.rig_profile import get_active_profile
            from calib import target_eval
            from scripts.rviz.rig_view import body_bounds
            from gui import state
            from v05 import v02_scene
            from v05.v02_batch import SLOTS, sides_for
            rig = get_active_profile()
            pose = dict(x=0.,y=0.,z=0.,roll=0.,pitch=0.,yaw=0.)
            geometry = dict(wheel_radius=.2,wheel_width=.3,wheel_base=1.2,wheel_tread=.8,
                            front_overhang=.35,rear_overhang=.25,left_overhang=.12,
                            right_overhang=.07,vehicle_height=.9)
            measured = replace(rig, measurement_status='provided', measurement_evidence='synthetic test fixture',
                               vehicle_geometry=geometry, base_to_kit=pose, imu_to_lidar=pose,
                               initial_mounts={s:pose for s in rig.sensors}, ground_plane=(0.,0.,1.,0.))
            assert measured.measurements_ready
            expected = np.array([[-.25,-.47,0.],[1.55,.52,.9]])
            np.testing.assert_allclose(body_bounds(measured), expected)
            wider_tires = replace(measured, vehicle_geometry=dict(geometry,wheel_width=.6))
            np.testing.assert_allclose(body_bounds(wider_tires), expected)
            with patch.object(target_eval, 'PROFILE', measured):
                np.testing.assert_allclose(target_eval.measured_vehicle_xy_bounds(), expected[:,:2].T)
            with patch.object(target_eval, 'PROFILE', wider_tires):
                np.testing.assert_allclose(target_eval.measured_vehicle_xy_bounds(), expected[:,:2].T)
            with patch.object(state, 'PROFILE', measured):
                partial = {'rig_profile':dict(measured.identity(), measurements_ready=True)}
                assert state.candidate_only(partial), 'missing delivery_ready must not imply formal approval'
                assert state.delivery_decision(partial, []) == 'WARN'
                assert '待标定验收' in state.rig_review(partial)['text']
            with TemporaryDirectory() as directory, patch.object(v02_scene, 'PROFILE', measured):
                directory = Path(directory)
                (directory/'suggested_extrinsics.yaml').write_text('sensor_kit_base_link: {}')
                cases = [dict(slot=s, bag='bag'+str(i), bounds=[[0,1],[0,1],[0,1]]) for i,s in enumerate(SLOTS)]
                rows = [dict(slot=s, pairs={a+'-'+b:dict(quality='PASS',matched_planes=3)
                                           for a,b in combinations(sides_for(s),2)}, summary={'valid':3}) for s in SLOTS]
                doc = dict(rig_profile=measured.identity(), accepted=True, failures=[],cases=cases,validation=rows)
                path = directory/'validation.json'
                for update in ({}, {'delivery_ready':True,'accepted':None}):
                    path.write_text(json.dumps(dict(doc, **update)))
                    try: v02_scene.SceneReport(directory)
                    except ValueError: pass
                    else: raise AssertionError('V05 needs both explicit readiness and explicit accepted True')
                path.write_text(json.dumps(dict(doc, delivery_ready=True)))
                assert not v02_scene.SceneReport(directory).candidate_only
        ''')

    def test_real_tk_shows_aps2_profile_and_candidate_export(self):
        if not os.environ.get('DISPLAY'):
            self.skipTest('Tk integration requires a display')
        self.run_profile('''
            import tkinter as tk, json
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from gui.app import APSCalibrationApp
            from gui.state import load_report
            from calib.rig_profile import get_active_profile
            root = tk.Tk()
            try:
                app = APSCalibrationApp(root)
                root.update_idletasks()
                text = app.dynamic.rig_status.cget('text')
                assert 'aps2' in text and '车体未测' in text
                report = dict(schema_version=1, overall_status='PENDING', delivery_ready=False,
                              rig_profile=dict(get_active_profile().identity(),measurements_ready=False),
                              gates={},artifacts={},four_lidars={},base_link={},target_eval={})
                with TemporaryDirectory() as directory:
                    path = Path(directory)/'report.json'
                    path.write_text(json.dumps(report))
                    app.dynamic._display_report(load_report(path))
                assert app.dynamic.badge.cget('text') == '仅候选 · 待实测'
                assert app.dynamic.export_button.cget('text') == '导出候选结果…'
            finally:
                root.destroy()
        ''')

    def test_legacy_vehicle_publisher_remains_standalone_outside_suite(self):
        with TemporaryDirectory() as directory:
            script = Path(directory)/'vehicle_bbox_publisher.py'
            shutil.copyfile(ROOT/'scripts/rviz/vehicle_bbox_publisher.py', script)
            env = os.environ.copy()
            env['APS_CALIBRATION_PROFILE'] = 'aps1'
            env['PYTHONPATH'] = os.pathsep.join(p for p in env.get('PYTHONPATH', '').split(os.pathsep)
                                              if p and str(ROOT) not in p)
            result = subprocess.run([sys.executable, str(script), '--help'], cwd=directory,
                                    env=env, capture_output=True, text=True, timeout=20)
            if result.returncode and "No module named 'rclpy'" in result.stderr:
                self.skipTest('Real ROS Python libraries unavailable for standalone compatibility test')
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn('--best-effort', result.stdout)
            env['APS_CALIBRATION_PROFILE'] = 'aps2'
            refused = subprocess.run([sys.executable, str(script), '--help'], cwd=directory,
                                     env=env, capture_output=True, text=True, timeout=20)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn('APS2 RViz requires', refused.stderr)


if __name__ == '__main__':
    unittest.main()
