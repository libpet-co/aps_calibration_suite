# APS2：front / left / right / rear 四颗 Airy

APS2 必须显式选择 rig。未指定时仍采用 APS1，保留原有 front/left/right/top 示例、视频、六摆位模板和历史结果的行为。APS2 的 rear 是真实后雷达，不是 top 的别名；四颗都按 Airy 处理。

## 先检查输入，再运行计算

```bash
python scripts/check_rig_profile.py --rig-profile aps2
```

随库 APS2 profile 有意保留所有物理量为空。上面的离线检查应列出缺失项并退出 2，不会访问车辆、启动 ROS 或生成外参。复制 [APS2 输入模板](../configs/rigs/aps2-four-airy.yaml) 到自己的测量文件，填入真实测量及证据，再检查该文件：

```bash
python scripts/check_rig_profile.py --rig-profile /absolute/path/aps2-measured.yaml
python scripts/launch_gui.py --rig-profile /absolute/path/aps2-measured.yaml --bag /absolute/path/aps2-bag
python scripts/run_calibration.py /absolute/path/aps2-bag --rig-profile /absolute/path/aps2-measured.yaml
```

profile 在模块/工作进程加载前选定；更换 profile 必须重启应用。GUI 顶部显示当前 profile 和缺失测量，报告、场景、缓存与模板绑定 profile 指纹。不能将 APS1 报告或快照加载成 APS2 结果。

`anchor` 固定为 front；`reference_sensor` 与 `ground_reference` 可独立配置实际数据的参考雷达，不能把更换参考雷达当作更换求解锚点。

## 需要提供什么

所有位姿采用 `parent ← child`，平移单位 m、roll/pitch/yaw 单位 rad；不要用零值代替未知量。

| 输入 | 来源和含义 |
|---|---|
| `initial_mounts.front/left/right/rear` | 当前车四颗 LiDAR 相对 `sensor_kit_base_link` 的实测/CAD 初值；每颗均需 x/y/z/roll/pitch/yaw。用于离线初始化，不声称已经完成最终标定。 |
| `base_to_kit` | `base_link ← sensor_kit_base_link` 的实测位姿；不得借用 APS1 或给缺失的 bag TF 补单位变换。 |
| `imu_to_lidar` | front LiDAR ← 该颗内置 IMU 的真实厂标刚体变换。优先读该台 Airy 的 DIFOP `IMU_CALIB_DATA`，核对方向、轴与单位；不需要拆机手量，也不能抄网上示例。 |
| `ground_plane` | 当前 `sensor_kit_base_link` 中实测地面 `[nx, ny, nz, d]`，满足 n·x+d=0。 |
| `vehicle_geometry` | 当前车 `wheel_radius/wheel_width/wheel_base/wheel_tread/front_overhang/rear_overhang/left_overhang/right_overhang/vehicle_height`，均为 m。横向 overhang 从轮中心线量到车体边界；车体 y 范围为 `[-wheel_tread/2-right_overhang, wheel_tread/2+left_overhang]`，不再加一次轮胎宽度。 |
| `measurement_status/measurement_evidence` | 完成真实测量后填写 `provided` 及可追溯证据；改状态不能替代测量。 |
| `target_height_range_m` | 实际靶标离地搜索高度上下限；未知时保持空，使用当前录包人工选定 ROI。 |

Airy 厂标 IMU 数据可从 [官方手册 C.17](https://robosense-robotics.github.io/product-manual/en/Airy/#c17-imu-calibration-data) 所述 DIFOP 读取。SDK 解析厂标 q/t 不等于自动旋转发布的 IMU 数据；同名 frame_id 也不代表 LiDAR 与 IMU 零外参。确认传感器数据已经按实际单位、轴和独立 frame 标注后，再交给标定流程。

## 录包和共视图

默认 APS2 话题仍为 `/sensing/lidar/{front,left,right,rear}/pointcloud_raw_ex`，frame 为 `rslidar_airy_{front,left,right,rear}`。`imu_topic` 默认为 `/sensors/imu/data`。这些是输入映射，不会启动车端驱动；若录的是 commissioning/raw-only 包，应按 `ros2 bag info` 和消息实际值修改 profile 的 `topics`、`frames`、`imu_topic`、`imu_frame`、`velocity_topic`，不要将 rear 消息改名成 top。

相邻候选图为 front–left、front–right、left–rear、right–rear。是否真的共视必须由数据确认；靶标覆盖度和门禁使用 profile 的配置图，不套 APS1 的固定 5/5。靶标应在各条有效相邻边都能看到的位置分别采集，尤其后侧边；不能只采前左/前右停顿后认定 rear 已验证。主流程允许从真实 profile 初值读取 raw-only 包，不要求伪造 `/tf_static`。

APS2 没有已测 geometry 或靶标高度且没有人工 ROI 时，自动靶标复验会明确跳过并报告需要测量/人工 ROI，不用 APS1 车身裁切范围或高度回退带掩盖未知量。人工 ROI 来自当前录包，仍只是候选复验。

APS2 保存的人工 ROI 使用 `roi_overrides.<完整 profile 指纹>.json`，文件内也记录 rig 身份；更换 profile 或 KIT 测量不会自动沿用旧范围。APS1 的原 `roi_overrides.json` 原样保留，APS2 不自动读取未绑定的旧 ROI。

## V05 与 RViz

内置 `v05/aps_templates.npz` 是 APS1 数据，APS2 禁止用其初始化或验收。动态流程的人工 ROI 不依赖该模板。确需运行旧式 V05 六摆位界面时，先生成当前车真实摆位的模板，再显式指定：

```bash
python -m v05.lidar_cube_viewer /absolute/path/aps2-static-bags \
  --rig-profile /absolute/path/aps2-measured.yaml \
  --target-templates /absolute/path/aps2-measured-targets.npz
```

APS2 摆位键为 `front_left_rear_A/B/C` 和 `front_right_rear_A/B/C`；A/B/C 不隐含 APS1 的 3 m 或 0.3 m 距离。只有实际有合适共视时才使用相应组。NPZ 必须含标量 `rig_profile_name`、`rig_profile_fingerprint`（当前 profile 的精确指纹）、`initialization_kind="measured"`，以及各摆位的 `<slot>_box`、`<slot>_faces` 有限 XYZ 数组，坐标属于当前车 `base_link`。给旧模板补标签不会使旧几何变成实测数据。

```bash
./scripts/rviz/offline_ab_rviz.sh /absolute/path/aps2-bag /absolute/path/new.candidate.yaml \
  --rig-profile /absolute/path/aps2-measured.yaml
```

离线 RViz 使用 rear 图层和对应真实 frame。车体参数未知时只显示明确标注的传感器 footprint，不将其当成车身、不按猜测车身裁点。原 `remote_rviz.sh` 包含 APS1 服务/DDS 改写流程，明确阻止 APS2 使用；本适配不访问车辆或重启服务。

## 输出边界

缺少物理测量或验证时，数值结果只能导出 `.candidate.yaml` 和候选报告，不能作为上车交付；V05 也保持 `delivery_ready=false`。数值收敛、四条共视边覆盖、IMU/时序一致性、独立数据复验和车辆物理输入均需逐项核验。任何自动驾驶启用、CAN 接管或正式外参发布不由 GUI 的候选导出动作完成。
