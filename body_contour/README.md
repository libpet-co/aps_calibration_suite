# APS Body Contour & Self-Band Mask Calibration Tools

本目录整合了 APS 车队用于**车身轮廓拟合、空气墙自车遮罩标定与近身点云扫描验证**的三套脚本工具集（仅包含源码与 JSON 几何配置模板，不含原始点云/二进制大文件）。

## 目录结构

### 1. `box_alignment/` — 车身边缘拟合与 `self_band_geometry.json` 生成
用于从多帧静态/实车扫描点云拟合车身轮廓边界，生成与验证 `self_band_geometry.json`：
- `fit_left.py` / `draw_comparison.py` / `live-preview.js`：左侧车身边缘拟合、对比可视化与预览配置。
- `after-self/`：`fit.py`（生成 `self_band_geometry.json`）、`replay_intrusion.py`（入侵回放核验）、`verify.py`（几何配置检查）。
- `refinement/`：`capture.py`（车端采集）、`fit_across_captures.py`（跨次采集联合拟合）、`refine.py`（轮廓细化）。

### 2. `side_mask_calibration/` — 侧雷达近地轮廓遮罩标定与 C++ 离线回放
用于单车侧雷达近地自车/地面误报分析、候选遮罩网格评估及基于 `aps_proximity_stop` 滤波器的离线回放：
- `plan/replay.cpp`：调用 `scheme2_pro_filter.hpp` 与 `sun_floor.hpp` 的离线 C++ 帧回放器。
- `plan/run.py`：批量回放真实数据与合成目标射线，对比不同候选几何配置（`P0_now.json`、`P1_bottom*.json`、`P2_nearbox*.json`、`P3_hitspots9.0.json`、`self_band_geometry.aps016.*.json`）的误报与漏报表现。
- `tools/`：车端采集（`cap.py`、`oncar*.py`）、CAD 射线遮挡分析（`cadray.py`）、BEV/条纹/固件对比及 Web 3D 数据导出脚本（`bev.py`、`fig_stripes.py`、`fwcmp.py`、`build_web.py` 等）。

### 3. `near_body_scan/` — 360° 近身轮廓点云扫描与前雷达噪声分析
用于全车近身点云分布审计、自车裁剪框（self-crop）内外回波统计及空气墙滤波器验证：
- `cap_front.py`：车端前向与近身原始点云采集。
- `full_body_scan.py`：360° 近身区域分区扫描与轮廓核对。
- `analyze_front.py` / `forensic_noise.py` / `deep_forensic.py` / `validate_filters.py`：前雷达近场噪点取证与过滤策略验证。

## 注意事项

- 部分分析脚本中的默认 `.npz` 数据路径指向离线采集工作目录，运行前请按实际采集数据路径修改或传参。
- `side_mask_calibration/plan/replay.cpp` 编译需配合 `aps_proximity_stop` 的 `scheme2_pro_filter.hpp` 与 `sun_floor.hpp` 头文件。
