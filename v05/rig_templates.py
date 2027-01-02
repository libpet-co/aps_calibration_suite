"""Select rig-bound target templates without borrowing legacy vehicle geometry."""
import os
from pathlib import Path

import numpy as np

from calib.rig_profile import get_active_profile


LEGACY_TEMPLATES = Path(__file__).with_name("aps_templates.npz")


def target_template_path(path=None):
    profile = get_active_profile()
    selected = path or os.environ.get("APS_CALIBRATION_TARGET_TEMPLATES")
    if selected is None:
        if profile.family != "aps1":
            raise ValueError("当前 rig 禁止使用 APS1 aps_templates.npz；请提供本车实测、绑定 rig 的 --target-templates，或使用动态流程的人工 ROI。")
        return LEGACY_TEMPLATES
    selected = Path(selected).expanduser().resolve()
    if profile.family != "aps1" and selected == LEGACY_TEMPLATES.resolve():
        raise ValueError("APS1 aps_templates.npz 不能作为当前 rig 的初值或验收依据。")
    if not selected.is_file():
        raise ValueError(f"靶标模板不存在：{selected}")
    return selected


def load_target_template(slot, path=None):
    """Return measured template arrays after checking the exact active rig identity."""
    profile = get_active_profile()
    selected = target_template_path(path)
    with np.load(selected, allow_pickle=False) as template:
        if profile.family != "aps1":
            required = {
                "rig_profile_name": profile.name,
                "rig_profile_fingerprint": profile.fingerprint,
                "initialization_kind": "measured",
            }
            for key, expected in required.items():
                if key not in template or np.asarray(template[key]).shape != () or str(template[key].item()) != expected:
                    raise ValueError(f"靶标模板必须含匹配当前 rig 的 {key}={expected!r}；不能复用 APS1 模板。")
        arrays = []
        for index, key in enumerate((slot + "_box", slot + "_faces")):
            if key not in template:
                raise ValueError(f"当前 rig 的靶标模板缺少 {key}")
            value = np.asarray(template[key], dtype=float)
            if not value.size or value.shape[-1:] != (3,) or not np.isfinite(value).all():
                raise ValueError(f"靶标模板 {key} 必须为有限 XYZ 数组")
            if (index == 0 and (value.ndim != 2 or len(value) < 2 or np.any(np.ptp(value, axis=0) <= 0))
                    or index == 1 and (value.ndim != 3 or value.shape[0] != 3 or value.shape[1] < 3)):
                raise ValueError(f'靶标模板 {key} 的包围盒/三面结构无效')
            arrays.append(value.copy())
    return tuple(arrays)
