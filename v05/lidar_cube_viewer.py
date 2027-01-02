#!/usr/bin/env python3
"""Open the six-bag V04 calibration viewer, optionally on a machine directory."""
import argparse
import os
from pathlib import Path
from calib.rig_profile import bootstrap_profile


def main():
    import sys
    argv = bootstrap_profile(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', help='含六个静态 bag 的机器目录')
    parser.add_argument('--front-only',action='store_true',help='对照运行，仅固定前雷达，关闭竞争面辅助确认')
    parser.add_argument('--target-templates', type=Path, help='当前 rig 的实测靶标模板；APS2 禁用内置 APS1 模板')
    args = parser.parse_args(argv)
    if args.target_templates:
        os.environ['APS_CALIBRATION_TARGET_TEMPLATES'] = str(args.target_templates.expanduser().resolve())
    folder = args.directory.expanduser().resolve() if args.directory else None
    if folder is not None and not folder.is_dir():
        parser.error(f'数据目录不存在：{folder}')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    if args.front_only:os.environ['V04_FRONT_ONLY']='1'
    from .v02_ui import main as show
    show(folder)


if __name__ == '__main__':
    main()
