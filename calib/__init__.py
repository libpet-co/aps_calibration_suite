"""四雷达和 base_link 标定模块。"""

import sys

from .rig_profile import bootstrap_profile, get_active_profile

sys.argv[1:] = bootstrap_profile(sys.argv[1:])
DEFAULT_IMU_FRAME = get_active_profile().imu_frame


def rig_metadata():
    rig = get_active_profile()
    return dict(**rig.identity(), sensors=list(rig.sensors), reference_sensor=rig.reference_sensor,
                measurements_ready=rig.measurements_ready,
                missing_measurements=list(rig.missing_measurements()))
