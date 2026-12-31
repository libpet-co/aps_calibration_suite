<h1 align="center">APS 全车标定外参汇总（独立数据分支 <code>extrinsics</code>）</h1>

<p align="center">
  <a href="https://github.com/libpet-co/aps_calibration_suite/tree/main">← 返回主代码分支 <code>main</code></a>
  &nbsp; · &nbsp;
  <a href="extrinsics/">浏览 <code>extrinsics/</code> 目录</a>
  &nbsp; · &nbsp;
  <a href="extrinsics/%E5%A4%96%E5%8F%82%E6%B1%87%E6%80%BB%E6%B8%85%E5%8D%95.md">原始汇总清单</a>
</p>

> [!IMPORTANT]
> 本分支（`extrinsics`）为**物理独立的数据分支**，与主代码分支 `main` 完全解耦：
> - 日常修改算法/GUI/文档并推送 `main` 时，**绝不会触碰或覆盖本分支中的任何外参文件**；
> - 仅在需要新增或更新实车标定外参时，通过主分支中的 `scripts/update_extrinsics_branch.sh` 单独更新并推送 `extrinsics` 分支。

---

# APS 全车最佳标定外参汇总清单

更新时间：2026-12-31

| 交付文件名 | 训练包 | 盲测包 | SHA-256 (前10位) | 选用理由与关键指标 |
|---|---|---|---|---|
| [`aps001_calibrated_tf_static.yaml`](extrinsics/aps001_calibrated_tf_static.yaml) | `base2sensorkit_20261223_141207` | `-` | `626e67782a` | 12/23 新增单包标定交付（原命名 `aps000`） |
| [`aps002_calibrated_tf_static.yaml`](extrinsics/aps002_calibrated_tf_static.yaml) | `base2sensorkit_20261222_181441` | `base2sensorkit_20261222_181621` | `7d30841e83` | 优于181621：p2p 27.8mm、bl盲测 0.59cm/0.91cm/s、Phase14复验靶标6/6 PASS (mean 2.12cm) |
| [`aps003_calibrated_tf_static.yaml`](extrinsics/aps003_calibrated_tf_static.yaml) | `base2sensorkit_20261217_142311` + 12/31 现场微调 | `base2sensorkit_20261217_142125` | `72c02ea233` | 2026-12-31 09:49 现场实车更新四雷达外参（kit `a5d1865a2627`，已实车 /tf_static 验真） |
| [`aps005_calibrated_tf_static.yaml`](extrinsics/aps005_calibrated_tf_static.yaml) | `base2sensorkit_20261228_171723` | `-` | `ecbf1a3440` | 2026-12-28 实车四雷达重标（sensors `fce9aec7598e` / kit `ea065da503ed`） |
| [`aps006_calibrated_tf_static.yaml`](extrinsics/aps006_calibrated_tf_static.yaml) | `base2sensorkit_20261221_141326` | `base2sensorkit_20261221_141539` | `bfd282f770` | 优于141539：p2p 30.4mm、bl盲测 0.56cm/0.54cm/s、靶标6/6 PASS (mean 1.68cm)；注：左雷达存在硬件畸变特征 |
| [`aps008_calibrated_tf_static.yaml`](extrinsics/aps008_calibrated_tf_static.yaml) | `base2sensorkit_20261224_175242` | `-` | `de2f2b8eff` | 2026-12-24 实车四雷达重标（kit `d77ce599e16e`，核心四雷达门禁全PASS，保留原 base_link->sk） |
| [`aps009_calibrated_tf_static.yaml`](extrinsics/aps009_calibrated_tf_static.yaml) | `base2sensorkit_20261222_175639` | `base2sensorkit_20261222_175821` | `eec3f82d18` | 优于175821：p2p 31.2mm、bl盲测 0.66cm/0.99cm/s、靶标5/6 PASS (mean 3.72cm)；注：左雷达存在pitch偏移特征 |
| [`aps010_calibrated_tf_static.yaml`](extrinsics/aps010_calibrated_tf_static.yaml) | `base2sensorkit_20261229_132210_sliced` | `-` | `f042d58734` | 2026-12-29 实车四雷达重标 + 车身轮廓横向居中 Δy=+1.45cm（sk_y=-0.006338, sk_z=1.702228；sensors `132cb0f9686e` / kit `8c6faffa2910`） |
| [`aps011_calibrated_tf_static.yaml`](extrinsics/aps011_calibrated_tf_static.yaml) | `base2sensorkit_20261224_104724` | `base2sensorkit_20261224_104549` | `52714df895` | 优于104549：bl盲测 0.82cm (vs 1.06cm)、四雷达盲测max 34.0mm (vs 37.0mm)、z_span 0.44cm、靶标6/6 PASS (mean 2.28cm) |
| [`aps012_calibrated_tf_static.yaml`](extrinsics/aps012_calibrated_tf_static.yaml) | `base2sensorkit_20261216_173920` + 12/27 居中 | `base2sensorkit_20261216_174316` | `fc0961b6a3` | 12/16 最优标定 + 2026-12-27 车身轮廓横向居中 Δy=-4.5mm（sk_y=0.007200；sensors `4aee41604f12`） |
| [`aps015_calibrated_tf_static.yaml`](extrinsics/aps015_calibrated_tf_static.yaml) | `base2sensorkit_20261228_202753_win180s` | `-` | `e393490fba` | 2026-12-28 实车四雷达重标（核心6/6 PASS、p2p 32.93mm、z_span 0.77cm、全四框裕度提升；2026-12-31 实车生效 sensors `b664bfa1bdc5` / kit `d660b58884bb`） |
| [`aps016_calibrated_tf_static.yaml`](extrinsics/aps016_calibrated_tf_static.yaml) | `base2sensorkit_20261215_152808` | `base2sensorkit_20261215_152607` | `c924454915` | overall=PASS，优于152607：p2p 31.4mm、bl盲测 0.51cm、靶标6/6 PASS (替换原桌面12/15旧版) |
| [`aps017_calibrated_tf_static.yaml`](extrinsics/aps017_calibrated_tf_static.yaml) | `base2sensorkit_20261215_170822` | `base2sensorkit_20261215_171013` | `8bb50e37f0` | 优于171013：p2p 31.5mm、bl盲测 0.50cm、靶标5/6 PASS (替换原桌面12/15旧版) |
| [`aps018_calibrated_tf_static.yaml`](extrinsics/aps018_calibrated_tf_static.yaml) | `base2sensorkit_20261226_110333` | `-` | `5b66d6fd32` | 12/26单包标定：核心6/6 PASS、p2p 54.80→37.70mm、z_span 4.48→2.08cm（车端运行配置沿用 lio_sliding sensors_calibration.yaml 9df340d13c 与 sensor_kit_calibration.yaml 97546418b7） |
| [`aps019_calibrated_tf_static.yaml`](extrinsics/aps019_calibrated_tf_static.yaml) | `base2sensorkit_20261215_143044` | `base2sensorkit_20261215_142616` | `d8cdf1a885` | 12/15批次最优（优于142616）：p2p 30.0mm、bl盲测 0.56cm（12/22新批次已更名为 `aps010`） |
| [`aps023_calibrated_tf_static.yaml`](extrinsics/aps023_calibrated_tf_static.yaml) | `base2sensorkit_20261215_175354` | `base2sensorkit_20261215_175531` | `f4288c3c74` | overall=PASS：p2p 31.4mm、bl盲测 0.47cm、靶标6/6 PASS (替换原桌面12/15旧版) |
| [`aps025_calibrated_tf_static.yaml`](extrinsics/aps025_calibrated_tf_static.yaml) | `base2sensorkit_20261223_141207` | `-` | `35cde05581` | 团队补充（源自原 `aps000`/`aps001` 同参，车辆编号 `APS025`） |

---

## 单独拉取或更新外参

### 仅下载 / 检出外参分支

```bash
git clone --branch extrinsics --single-branch https://github.com/libpet-co/aps_calibration_suite.git aps_extrinsics
```

### 单独更新外参（不影响 `main` 分支）

在主仓库根目录下运行专用同步脚本（默认预览变更，确认无误再加 `--push` 单独推送 `extrinsics` 分支）：

```bash
# 同步整个外参目录（先预览）
./scripts/update_extrinsics_branch.sh /path/to/extrinsics_dir --dry-run

# 仅更新单个或多个车辆 YAML，并单独推送到 extrinsics 分支
./scripts/update_extrinsics_branch.sh /path/to/aps003_calibrated_tf_static.yaml --push
```
