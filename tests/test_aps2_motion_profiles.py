"""Profile isolation and fail-closed motion/delivery tests; all geometry is synthetic."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class APS2MotionProfileTests(unittest.TestCase):
    def run_profile(self, code, *, measured_initials=False, complete_measurements=False):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, APS_CALIBRATION_PROFILE="aps2", PYTHONDONTWRITEBYTECODE="1")
            if measured_initials:
                # Artificial coordinates exercise transforms, not a real vehicle's values.
                poses = {s: dict(x=i*.2+.1, y=.1, z=.8, roll=.01, pitch=.02, yaw=.03)
                         for i, s in enumerate(("front", "left", "right", "rear"))}
                config = dict(extends="aps2", name="aps2-synthetic-inputs", initial_mounts=poses,
                              base_to_kit=dict(x=.1, y=.2, z=.3, roll=.01, pitch=.02, yaw=.03),
                              imu_to_lidar=dict(x=.01, y=.02, z=.03, roll=.04, pitch=.05, yaw=.06),
                              ground_plane=[0., 0., 1., 0.])
                if complete_measurements:
                    from calib.rig_profile import GEOMETRY_KEYS
                    config.update(measurement_status="provided", measurement_evidence="synthetic unit-test fixture only",
                                  vehicle_geometry=dict.fromkeys(GEOMETRY_KEYS, .1))
                profile = Path(directory)/"synthetic-rig.yaml"
                profile.write_text(yaml.safe_dump(config))
                env["APS_CALIBRATION_PROFILE"] = str(profile)
            result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)],
                                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_front_reference_and_four_rear_frames_in_motion_cache(self):
        self.run_profile("""
            import json,tempfile
            from pathlib import Path
            import numpy as np
            from calib.rig_profile import get_active_profile
            from calib.calibrate_base import load_run
            from calib.calibrate_flat_ground import SENSORS
            rig=get_active_profile()
            assert rig.reference_sensor=='front' and set(SENSORS)=={'front','left','right','rear'}
            mounts=np.tile(np.eye(4),(4,1,1)); mounts[SENSORS.index('front'),0,3]=2.
            data=dict(track=np.array([[1.,*np.eye(4).ravel()],[2.,*np.eye(4).ravel()]]),mounts=mounts,
                sensors=np.array(SENSORS),reference_sensor='front',rig_identity_json=json.dumps(rig.identity()),
                velocity_feedback_json=json.dumps(dict(source='recorded_feedback',topic=rig.velocity_topic,
                    message_type='autoware_vehicle_msgs/msg/VelocityReport',samples=20,max_gap_s=.1)),
                **{s:np.empty((0,4)) for s in SENSORS})
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/'motion.npz'; np.savez(p,**data)
                run=load_run(p); assert run['poses'][0,0,3]==-2.
                data['rig_identity_json']=json.dumps(dict(name='aps1',sha256='x'))
                np.savez(p,**data)
                try: load_run(p)
                except ValueError: pass
                else: raise AssertionError('Cross-rig cache accepted')
                del data['rig_identity_json']; np.savez(p,**data)
                try: load_run(p)
                except ValueError: pass
                else: raise AssertionError('Legacy cache accepted as APS2')
        """)

    def test_no_factory_identity_fallback_and_no_pending_full_export(self):
        self.run_profile("""
            import json,tempfile
            from pathlib import Path
            from calib.extract_motion import apply_profile_priors,TransformGraph
            from calib.pipeline import export_calibrated_tf_static_from_report
            from calib import rig_metadata
            try: apply_profile_priors(TransformGraph())
            except ValueError as e: assert 'four' in str(e)
            else: raise AssertionError('Missing measurement became identity')
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/'report.json'
                p.write_text(json.dumps(dict(rig_profile=rig_metadata(),delivery_ready=False)))
                try: export_calibrated_tf_static_from_report(p)
                except ValueError as e: assert 'pending' in str(e)
                else: raise AssertionError('Pending report exported full vehicle')
        """)

    def test_offline_measured_graph_and_correct_front_imu_parent(self):
        self.run_profile("""
            import numpy as np
            from calib.extract_motion import apply_profile_priors,TransformGraph,resolve_tf,KIT
            from calib.rig_profile import get_active_profile
            from calib.calibrate_flat_ground import pose_to_mat
            from calib.pipeline import _delivery_transforms,build_calibrated_tf_static
            rig=get_active_profile(); graph=apply_profile_priors(TransformGraph())
            assert not rig.measurements_ready
            kit={rig.frames[s]:rig.initial_mounts[s] for s in rig.sensors}
            imu=resolve_tf(graph,KIT,rig.imu_frame)
            from calib.calibrate_flat_ground import mat_to_pose
            tree,parent=_delivery_transforms(kit,rig.base_to_kit,rig.imu_frame,mat_to_pose(imu),graph)
            assert parent==rig.frames['front']
            np.testing.assert_allclose(pose_to_mat(tree[parent][rig.imu_frame]),pose_to_mat(rig.imu_to_lidar),atol=1e-12)
            merged,_=build_calibrated_tf_static(None,tree,factory_edges=graph)
            assert set(merged[KIT])==set(rig.frames.values())
            assert 'rslidar' not in str(merged) or 'rslidar_airy' in str(merged)
            assert not any(child in ('rslidar','imu_link') for children in merged.values() for child in children)
            assert all(source['source']=='rig_profile_measured_initial' for source in graph.sources.values())
        """, measured_initials=True)

    def test_active_four_pair_gate_does_not_require_legacy_five(self):
        self.run_profile("""
            from calib.pipeline import _static_gate,PAIRS
            def score():
                return dict(point_to_plane=dict(pairs={f'{a}-{b}':{name:dict(overall=dict(count=5,rms_mm=1.,median_abs_mm=1.)) for name in ('tf_static','calibrated')} for a,b in PAIRS}),z_span_rms_cm={'tf_static':1.,'calibrated':1.})
            static=dict(endpoint_roles=['start','end'],start_end=score(),all=score())
            assert len(PAIRS)==4 and _static_gate(static)['status']=='PASS'
            pair=next(iter(static['all']['point_to_plane']['pairs'].values()))
            pair['calibrated']['overall']['count']=0
            assert _static_gate(static)['status']=='WARN'
        """)

    def test_velocity_report_type_and_missing_feedback_are_not_faked(self):
        self.run_profile("""
            from pathlib import Path
            import tempfile,yaml
            from calib.extract_motion import require_velocity_report_source,VEL_TOPIC
            from calib.segmentation import detect_segments
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/'metadata.yaml'
                info=dict(rosbag2_bagfile_information=dict(topics_with_message_count=[dict(topic_metadata=dict(name=VEL_TOPIC,type='geometry_msgs/msg/Twist'),message_count=100)]))
                p.write_text(yaml.safe_dump(info))
                try: require_velocity_report_source(Path(folder))
                except ValueError as e: assert 'VelocityReport' in str(e)
                else: raise AssertionError('Command proxy accepted as feedback')
                info['rosbag2_bagfile_information']['topics_with_message_count'][0]['topic_metadata']['type']='autoware_vehicle_msgs/msg/VelocityReport'
                p.write_text(yaml.safe_dump(info)); require_velocity_report_source(Path(folder))
            try: detect_segments({}, {})
            except ValueError as e: assert 'VelocityReport' in str(e)
            else: raise AssertionError('Missing feedback became stationary')
        """)

    def test_pending_candidate_pipeline_and_cli_status(self):
        self.run_profile("""
            import hashlib,json,tempfile
            from pathlib import Path
            from unittest.mock import patch
            import yaml
            from sensor_msgs.msg import Imu
            from rclpy.serialization import serialize_message
            from calib import pipeline
            from calib.extract_motion import TransformGraph,apply_profile_priors,resolve_tf,KIT
            from calib.calibrate_flat_ground import mat_to_pose
            rig=pipeline.RIG; graph=apply_profile_priors(TransformGraph())
            msg=Imu(); msg.header.frame_id=rig.imu_frame
            def fake_four(bag,**kwargs):
                assert kwargs['strict_feedback'] is False
                out=kwargs['output_dir']; out.mkdir(parents=True,exist_ok=True)
                relative=out/'relative.yaml'
                relative.write_text(yaml.safe_dump({KIT:{rig.frames[s]:rig.initial_mounts[s] for s in rig.sensors}}))
                return dict(calibrated_extrinsics_yaml=str(relative),lidar_extrinsics_sha256=hashlib.sha256(relative.read_bytes()).hexdigest(),segments_path=str(out/'segments.json'),artifacts={},holdout=None)
            names=('zero_leakage','four_lidars_convergence','four_lidars_condition','sensor_health','per_lidar_consistency','holdout_regression','static_self_check','base_link_keyframes','target_eval')
            gates={name:dict(status='PASS') for name in names}; gates['holdout_regression']=dict(status='SKIPPED',checked=0); gates['target_eval']=dict(status='SKIPPED')
            with tempfile.TemporaryDirectory() as folder:
                bag=Path(folder)/'bag'; bag.mkdir(); out=Path(folder)/'out'
                with patch.object(pipeline,'run_four_lidars_calibration',side_effect=fake_four),patch.object(pipeline,'_read_factory_tf',return_value=graph),patch('calib.extract_motion.messages',return_value=iter([(rig.imu_topic,serialize_message(msg))])),patch.object(pipeline,'_gates',return_value=gates):
                    report=pipeline.run_calibration_pipeline(bag,output_dir=out,skip_base_link=True,skip_target_eval=True)
                assert report['overall_status']=='PENDING' and report['delivery_ready'] is False
                assert report['calibration_accepted'] is False
                assert Path(report['artifacts']['sensor_kit_calibration']).name=='sensor_kit_calibration.candidate.yaml'
                assert not (out/'sensor_kit_calibration.yaml').exists()
                assert not list(bag.glob('*calibrated_tf_static*'))
                output=yaml.safe_load(Path(report['artifacts']['sensor_kit_calibration']).read_text())
                assert set(output[KIT])==set(rig.frames.values())
                with patch.object(pipeline,'run_calibration_pipeline',return_value=report):
                    assert pipeline.main([str(bag)])==2
        """, measured_initials=True)

    def test_provided_measurements_do_not_bypass_missing_holdout_evidence(self):
        self.run_profile("""
            import tempfile,json,hashlib
            from pathlib import Path
            from unittest.mock import patch
            import yaml
            from calib import pipeline
            from calib.extract_motion import TransformGraph,apply_profile_priors,resolve_tf,KIT
            from calib.calibrate_flat_ground import mat_to_pose
            rig=pipeline.RIG; assert rig.measurements_ready
            graph=apply_profile_priors(TransformGraph()); digest=None
            def fake_four(bag,**kwargs):
                global digest
                assert kwargs['strict_feedback'] is True
                out=kwargs['output_dir']; out.mkdir(parents=True,exist_ok=True)
                path=out/'relative.yaml'; path.write_text(yaml.safe_dump({KIT:{rig.frames[s]:rig.initial_mounts[s] for s in rig.sensors}}))
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                return dict(calibrated_extrinsics_yaml=str(path),lidar_extrinsics_sha256=digest,segments_path=str(out/'segments.json'),artifacts={},holdout=dict(artifacts={}))
            def fake_base(*args,**kwargs):
                return dict(lidar_extrinsics_sha256=digest,imu_frame=rig.imu_frame,imu_extrinsic=mat_to_pose(resolve_tf(graph,KIT,rig.imu_frame)),candidate=rig.base_to_kit,artifacts={})
            gates={name:dict(status='PASS') for name in ('zero_leakage','four_lidars_convergence','four_lidars_condition','sensor_health','per_lidar_consistency','holdout_regression','static_self_check','base_link_keyframes','target_eval')}
            gates['holdout_regression']=dict(status='SKIPPED',checked=0)
            with tempfile.TemporaryDirectory() as folder:
                bag=Path(folder)/'train'; bag.mkdir(); holdout=Path(folder)/'other'; holdout.mkdir(); out=Path(folder)/'out'
                with patch.object(pipeline,'run_four_lidars_calibration',side_effect=fake_four),patch.object(pipeline,'run_base_link_calibration',side_effect=fake_base),patch.object(pipeline,'_read_factory_tf',return_value=graph),patch.object(pipeline,'_evaluate_targets',return_value=dict(status='PASS')),patch.object(pipeline,'_gates',return_value=gates):
                    report=pipeline.run_calibration_pipeline(bag,output_dir=out,holdout_bag=holdout,skip_target_eval=True)
                assert report['overall_status']=='PENDING' and report['delivery_ready'] is False
                assert report['gates']['independent_validation']['status']=='PENDING'
                assert not (out/'sensor_kit_calibration.yaml').exists()
        """, measured_initials=True, complete_measurements=True)

    def test_inactive_directions_cannot_supply_holdout_evidence(self):
        self.run_profile("""
            from calib.pipeline import _holdout_regression,RIG
            surfaces={s:dict(count=10,rms_mm=1.,median_abs_mm=1.) for s in ('overall','structure','ground')}
            residuals=dict(tf_static=surfaces,held_out=surfaces)
            inactive={f'top<-unknown{i}':dict(residuals=residuals) for i in range(8)}
            assert _holdout_regression(dict(directions=inactive))['checked']==0
            active={f'{a}<-{b}':dict(residuals=residuals) for a,b in RIG.directions}
            result=_holdout_regression(dict(directions=dict(**inactive,**active)))
            assert result['checked']==24 and result['status']=='PASS'
        """)

    def test_malformed_raw_scan_retry_and_all_four_successful_decodes(self):
        self.run_profile("""
            import json,tempfile
            from pathlib import Path
            from unittest.mock import patch
            import numpy as np,yaml
            from rclpy.serialization import serialize_message
            from tests.test_extract_motion import UnpackTimedPc2Tests
            from calib import extract_motion as motion
            rig=motion.RIG
            def cloud(sensor,index,bad=False):
                msg=UnpackTimedPc2Tests._make_cloud([0xFFFFFFFF if bad else 0])
                msg.header.frame_id=rig.frames[sensor]
                msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(index*200_000_000,1_000_000_000)
                return next(t for t,s in rig.topics.items() if s==sensor),serialize_message(msg)
            graph=motion.apply_profile_priors(motion.TransformGraph())
            times=np.arange(100)*.05+.05
            data=motion.MotionData(np.column_stack((times,np.zeros((100,3)))),np.column_stack((times,np.zeros((100,6)))),graph,rig.imu_frame,motion.resolve_tf(graph,motion.KIT,rig.imu_frame))
            good=[cloud(s,i) for i in range(1,18) for s in rig.sensors]
            retry=[cloud('front',1,True),*good]
            points=np.ones((1,3))
            with tempfile.TemporaryDirectory() as folder:
                relative=Path(folder)/'relative.yaml'
                relative.write_text(yaml.safe_dump({motion.KIT:{rig.frames[s]:rig.initial_mounts[s] for s in rig.sensors}}))
                def run(records,name):
                    output=Path(folder)/name
                    with patch.object(motion,'motion_data',return_value=data),patch.object(motion,'messages',return_value=records),patch.object(motion,'fit_ground_plane',return_value=(0.,0.,1.,.1,500)),patch.object(motion,'extract_planar_patches',return_value=(points,points)),patch.object(motion,'register',return_value=(np.eye(4),500,.001)):
                        motion._extract(Path('synthetic'),output,relative,True,1,None)
                    return output
                output=run(retry,'motion.npz')
                with np.load(output) as result:
                    assert len(result['track'])==17
                    raw=json.loads(str(result['raw_gate_json']))
                    assert raw['total']['front']==18 and raw['decoded']['front']==17
                    assert all(raw['decoded'][s]==17 for s in rig.sensors)
                missing=[record for record in good if record[0]!=next(t for t,s in rig.topics.items() if s=='rear')]
                try: run([cloud('rear',1,True),*missing],'missing.npz')
                except ValueError as e: assert 'missing rear' in str(e)
                else: raise AssertionError('Malformed-only rear input counted as valid raw coverage')
        """, measured_initials=True)

    def test_pipeline_target_requires_every_active_pair_with_three_planes(self):
        self.run_profile("""
            from copy import deepcopy
            import tempfile,hashlib
            from pathlib import Path
            from unittest.mock import patch
            import yaml
            from calib import pipeline
            from calib.extract_motion import TransformGraph,apply_profile_priors,resolve_tf,KIT
            from calib.calibrate_flat_ground import mat_to_pose
            rig=pipeline.RIG; assert rig.measurements_ready
            graph=apply_profile_priors(TransformGraph()); digest=None
            expected=sorted('-'.join(sorted(pair)) for pair in pipeline.PAIRS)
            summary=dict(possible_pairs=4,unique_pairs=4,covered_pairs=expected,missing_pairs=[])
            pairs={name:dict(status='PASS',matched_planes=3) for name in expected}
            target=dict(status='PASS',summary=summary,segments=[dict(candidates=dict(calibrated=dict(locked_native_planes=dict(pairs=pairs))))])
            assert pipeline._target_gate(dict(status='PASS'))['status']=='PENDING'
            assert pipeline._target_gate(dict(status='PASS',summary=summary))['status']=='PASS'
            bad=deepcopy(target); bad['segments'][0]['candidates']['calibrated']['locked_native_planes']['pairs'][expected[0]]['status']='FAIL'
            assert pipeline._target_gate(bad)['status']=='FAIL'
            bad=deepcopy(target); bad['segments'][0]['candidates']['calibrated']['locked_native_planes']['pairs'][expected[0]]['matched_planes']=2
            assert pipeline._target_gate(bad)['status']=='PENDING'
            def fake_four(bag,**kwargs):
                global digest
                assert kwargs['strict_feedback'] is True
                out=kwargs['output_dir']; out.mkdir(parents=True,exist_ok=True)
                path=out/'relative.yaml'; path.write_text(yaml.safe_dump({KIT:{rig.frames[s]:rig.initial_mounts[s] for s in rig.sensors}}))
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                return dict(calibrated_extrinsics_yaml=str(path),lidar_extrinsics_sha256=digest,segments_path=str(out/'segments.json'),artifacts={},holdout=dict(artifacts={}))
            def fake_base(*args,**kwargs):
                return dict(lidar_extrinsics_sha256=digest,imu_frame=rig.imu_frame,imu_extrinsic=mat_to_pose(resolve_tf(graph,KIT,rig.imu_frame)),candidate=rig.base_to_kit,artifacts={})
            def gates(lidars,base,observed):
                result={name:dict(status='PASS') for name in ('zero_leakage','four_lidars_convergence','four_lidars_condition','sensor_health','per_lidar_consistency','holdout_regression','static_self_check','base_link_keyframes')}
                result['holdout_regression']['checked']=24
                result['target_eval']=pipeline._target_gate(observed)
                return result
            with tempfile.TemporaryDirectory() as folder:
                bag=Path(folder)/'train'; bag.mkdir(); holdout=Path(folder)/'other'; holdout.mkdir()
                for complete in (False,True):
                    observed=deepcopy(target)
                    if not complete:
                        # An old/full summary cannot hide a missing actual observation.
                        del observed['segments'][0]['candidates']['calibrated']['locked_native_planes']['pairs'][expected[-1]]
                    out=Path(folder)/str(complete)
                    with patch.object(pipeline,'run_four_lidars_calibration',side_effect=fake_four),patch.object(pipeline,'run_base_link_calibration',side_effect=fake_base),patch.object(pipeline,'_read_factory_tf',return_value=graph),patch.object(pipeline,'_evaluate_targets',return_value=observed),patch.object(pipeline,'_gates',side_effect=gates):
                        report=pipeline.run_calibration_pipeline(bag,output_dir=out,holdout_bag=holdout)
                    assert report['delivery_ready'] is complete
                    assert report['calibration_accepted'] is False
                    assert report['overall_status']==('PASS' if complete else 'PENDING')
                    assert (out/'sensor_kit_calibration.yaml').exists() is complete
                    if not complete:
                        assert report['gates']['target_eval']['status']=='PENDING'
                        assert report['gates']['target_eval']['coverage']['unique_pairs']==3
                        assert report['gates']['target_eval']['coverage']['summary_consistent'] is False
                        assert (out/'sensor_kit_calibration.candidate.yaml').is_file()
        """, measured_initials=True, complete_measurements=True)


if __name__ == "__main__":
    unittest.main()
