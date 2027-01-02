"""Rig-specific RViz displays and measured body bounds; no ROS or vehicle access."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import yaml
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from calib.rig_profile import get_active_profile


def sensor_frame(sensor, frame, profile=None):
    profile = profile or get_active_profile()
    actual = str(frame).lstrip('/')
    if profile.family != 'aps1' and actual != profile.frames[sensor]:
        raise ValueError(f'{sensor} frame must be {profile.frames[sensor]!r}, got {actual!r}; no top/rear alias')
    return actual or profile.frames[sensor]


def measured_profile_edges(profile=None):
    """Build offline geometry solely from supplied poses, never fill a missing pose."""
    profile = profile or get_active_profile()
    edges = {}
    def add(parent, child, pose):
        if pose is not None:
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_euler('xyz', [pose[k] for k in ('roll', 'pitch', 'yaw')]).as_matrix()
            matrix[:3, 3] = [pose[k] for k in 'xyz']
            edges[parent, child] = matrix
    add('base_link', 'sensor_kit_base_link', profile.base_to_kit)
    for sensor, pose in profile.initial_mounts.items():
        add('sensor_kit_base_link', profile.frames[sensor], pose)
    add(profile.frames['front'], profile.imu_frame, profile.imu_to_lidar)
    return edges


def body_bounds(profile=None):
    profile = profile or get_active_profile()
    g = profile.vehicle_geometry
    if not profile.measurements_ready or any(value is None for value in g.values()):
        return None
    return ((-g['rear_overhang'], -g['wheel_tread'] / 2 - g['right_overhang'], 0.),
            (g['wheel_base'] + g['front_overhang'],
             g['wheel_tread'] / 2 + g['left_overhang'], g['vehicle_height']))


def write_view_config(source, output, profile=None):
    profile = profile or get_active_profile()
    document = yaml.safe_load(Path(source).read_text(encoding='utf-8'))
    for display in document.get('Visualization Manager', {}).get('Displays', []):
        topic = display.get('Topic')
        if (isinstance(topic, dict) and topic.get('Value') == '/aps_calib_check/raw_voxel/top/pointcloud'
                and profile.family == 'aps2'):
            topic['Value'] = '/aps_calib_check/raw_voxel/rear/pointcloud'
            display['Name'] = 'LiDAR_Rear_White'
        if display.get('Name') == 'Vehicle_BBox_Translucent' and body_bounds(profile) is None:
            display['Name'] = 'Sensor_Footprint_Not_Vehicle_Geometry'
    Path(output).write_text(yaml.safe_dump(document, sort_keys=False), encoding='utf-8')
    return Path(output)


@contextmanager
def profile_rviz_config(source):
    source = Path(source)
    if get_active_profile().family == 'aps1':
        yield source
        return
    with TemporaryDirectory(prefix='aps-rviz-profile-') as directory:
        yield write_view_config(source, Path(directory) / source.name)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_view_config(args.config, args.output)


if __name__ == '__main__':
    main()
