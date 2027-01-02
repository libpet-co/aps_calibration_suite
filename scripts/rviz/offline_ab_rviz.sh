#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 2 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  cat << EOF
用法:
  $(basename "$0") <静止点云.npz 或 MCAP录包目录> <新外参YAML> [额外参数]

说明:
  - 第 1 个参数支持直接传入剪好的静止点云 .npz（0.05 秒秒开），也支持传入 ROS 2 录包目录或单个 .mcap/.db3 文件；
  - 默认自动提取快照/录包内原厂 /tf_static 作为 OLD，用 <新外参YAML> 作为 NEW；
  - 附加 --play 可整段动态播放 .mcap/.db3（支持 Space 暂停、←/→ 后退/前进 1s、[/] 5s、,/. 逐帧 0.1s、1/2 实时切外参）；
  - 通过 cyclonedds_local.xml 锁定纯本机回环 (lo) 运行，完全不连/不影响实车。

示例:
  # 单静止帧秒切
  $(basename "$0") outputs/static_samples/aps003_static.npz \\
    outputs/aps003_calibrated_tf_static.yaml
  # 整段动态播放 + 暂停/前进/后退 + 随时切 OLD/NEW
  $(basename "$0") data/aps003/base2sensorkit_bag \\
    data/aps003/base2sensorkit_bag/aps003_calibrated_tf_static.yaml --play
EOF
  exit 0
fi

INPUT_SRC="$1"
NEW_YAML="$2"
shift 2
PROFILE_ARGS=()
EXTRA_ARGS=("$@")
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
  if [[ "${EXTRA_ARGS[i]}" == "--rig-profile" ]]; then
    if (( i + 1 >= ${#EXTRA_ARGS[@]} )); then
      echo "--rig-profile requires aps1/aps2 or an absolute YAML path" >&2
      exit 2
    fi
    PROFILE_ARGS=(--rig-profile "${EXTRA_ARGS[i+1]}")
  elif [[ "${EXTRA_ARGS[i]}" == --rig-profile=* ]]; then
    PROFILE_ARGS=(--rig-profile "${EXTRA_ARGS[i]#*=}")
  fi
done

source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOCALHOST_ONLY=0
export CYCLONEDDS_URI="file://${SCRIPT_DIR}/cyclonedds_local.xml"

RVIZ_PID=""
VIEW_CONFIG=""
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$RVIZ_PID" ]]; then
    kill "$RVIZ_PID" 2>/dev/null || true
    wait "$RVIZ_PID" 2>/dev/null || true
  fi
  if [[ -n "$VIEW_CONFIG" ]]; then rm -f -- "$VIEW_CONFIG"; fi
}
trap cleanup EXIT INT TERM

VIEW_CONFIG="$(mktemp --suffix=.rviz)"
python3 "${SCRIPT_DIR}/rig_view.py" --config "${SCRIPT_DIR}/aps_offline_ab.rviz" --output "$VIEW_CONFIG" "${PROFILE_ARGS[@]}"
rviz2 -d "$VIEW_CONFIG" >/dev/null 2>&1 &
RVIZ_PID=$!

if [[ -f "$INPUT_SRC" && "$INPUT_SRC" == *.npz ]]; then
  python3 "${SCRIPT_DIR}/offline_ab_rviz.py" --snapshot "$INPUT_SRC" --new-yaml "$NEW_YAML" "$@"
else
  python3 "${SCRIPT_DIR}/offline_ab_rviz.py" --bag "$INPUT_SRC" --new-yaml "$NEW_YAML" "$@"
fi
