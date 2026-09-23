# deepAndColmap —— 位姿 + 深度生成流水线

把**已切分好的**帧目录（`data/sequence_k`）加工成 EndoGaussian `endonerf` 分支可直接训练的场景：

```
data/endonerf/<scene>/
├── images/            # 帧图（保留原始文件名 → 字典序 = 时间序）
├── masks/             # 占位全黑（全图有效）；真 mask 到位后同文件名覆盖即可
├── monodepth/         # 单目深度（Depth-Anything-V2）：RGB 三通道 PNG，v∈[1,255]，近=大
├── poses_bounds.npy   # (N,17) float64，LLFF 约定（位姿平移已按 α 与深度统一尺度）
├── poses_meta.json    # 内参 / 覆盖率 / 尺度 α / 插值与剔除记录
├── validate.json      # 自检报告（check_scene.py）
├── validate_plot.png  # 目检图：相机轨迹 + 稀疏点云
├── sparse_points.ply  # COLMAP 稀疏点（已按 α 缩放，仅供目检）
├── scene_meta.json    # 目录组织记录
├── _colmap/           # database.db / sparse/ / undistorted/ / colmap.log
├── poses_work/        # colmap_meta.json / sparse_points.npy / obs.npz
└── unregistered/      # 未注册且无法插值的帧（如有）
```

---

## 1. 快速开始

```bash
# ① 先用最小的一段（63 帧）打通全流程 —— 强烈建议
python scripts/deepAndColmap/run_pipeline.py --seqs sequence_1 --only seq_1

# ② 看自检报告与目检图，确认无误后再批量
python scripts/deepAndColmap/run_pipeline.py --skip build

# ③ 训练（需 GPU）
python train.py -s data/endonerf/seq_1 --port 6017 \
    --expname endonerf/seq_1 --configs arguments/endonerf/seq_1.py
```

`run_pipeline.py` 依次调用 6 个步骤，日志在 `data/endonerf/logs/<scene>.<step>.log`：

| 步骤 | 脚本 | 产物 |
|---|---|---|
| build | `build_scene_dirs.py` | `images/`（硬链接）+ `masks/` 占位 |
| colmap | `make_poses.py --stage colmap` | `_colmap/`、`poses_work/*`（位姿/内参/稀疏点/2D 观测） |
| depth | `make_monodepth.py` | `monodepth/*.png` + `monodepth_meta.json` |
| finalize | `make_poses.py --stage finalize` | `poses_bounds.npy`、`poses_meta.json`（含尺度 α） |
| check | `check_scene.py` | `validate.json`、`validate_plot.png`（失败时退出码 1） |
| config | `make_configs.py` | `arguments/endonerf/<scene>.py`（`mode='monocular'`） |

只跑其中几步：`--skip build colmap`；只挑场景：`--only seq_3 seq_4`。

---

## 2. 单个脚本用法

### 2.1 `build_scene_dirs.py` —— 组织场景目录

```bash
python scripts/deepAndColmap/build_scene_dirs.py --dry-run                  # 预览
python scripts/deepAndColmap/build_scene_dirs.py                            # 6 个 sequence → seq_1..seq_6
python scripts/deepAndColmap/build_scene_dirs.py --name-map sequence_3=cut_a # 自定义场景名
python scripts/deepAndColmap/build_scene_dirs.py --extra-image seq_4=../image_3/00565.png
```

- 默认**硬链接**（同盘零拷贝），跨盘自动退回复制；`--copy` 强制复制。
- 额外帧按文件名插进序列（原帧号命名 → 排序即时间序）。
- 占位 mask 全黑 → `mask = 1 - 0/255 = 1` → 全图像素有效。

> ⚠️ 全有效会让初始点云 = 全图 100 万点（单目分支拿 frame 0 全部有效像素反投影）。
> 显存吃紧时先给一个粗略 mask（例如把器械/暗区涂黑），或降低训练分辨率。

### 2.2 `make_poses.py` —— COLMAP SfM → `poses_bounds.npy`

```bash
# 阶段 1：SfM（可多场景）
python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_1 --stage colmap

# 阶段 2：尺度对齐 + 写 poses_bounds.npy（需先有 monodepth/）
python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_1 --stage finalize

# 一次跑完（深度已存在时）
python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_1 --stage all
```

关键参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--camera-model` | `SIMPLE_RADIAL` | 自由度比 OPENCV 少，内镜场景更稳 |
| `--init-fov-deg` | `70` | 内参初值 FOV（主点=图像中心、畸变 0）。先验错太多会 SfM 失败 |
| `--no-init-params` | 关 | 完全放开内参估计（弱纹理时容易跑飞） |
| `--refine-focal` | `1` | BA 中是否优化焦距；想要完全固定用 `0` |
| `--refine-extra-params` | `0` | 非刚性场景建议关掉畸变优化 |
| `--matcher` | `exhaustive` | 失败时换 `sequential`（内镜帧间位移小，通常更稳） |
| `--sift-affine` | 关 | SIFT 仿射不变，弱纹理/大视角差时打开 |
| `--interp-gap` | `1` | 未注册帧两侧间隔 ≤ 该值则插值补位姿 |
| `--resume` | 关 | 复用已有 `_colmap/`；默认**清空重跑**（残留 database 会让 feature_extractor 报错） |
| `--keep-undistorted-images` | 关 | 默认删掉 undistort 图像省磁盘（只为取 PINHOLE 内参） |
| `--use-undistorted-images` | 关 | 用 undistort 图像替换 `images/`（原图备份 `images_original/`，会清空 `monodepth/`） |

约定（与 `scene/endo_loader.py` 严格一致，勿改）：

```
poses_bounds[i] = [ R_c2w(9) | α·t_c2w(3) | h, w, f(3) | near, far(2) ]
```
- **不做** LLFF 的 y/z 翻转：loader 里那句翻转是注释掉的，官方 EndoNeRF 数据 `R0 = I` 也印证存的是原始 COLMAP cam2world。
- `f = (fx+fy)/2`（undistort 后 PINHOLE）；主点强制假定为图像中心（loader 硬编码 `W//2, H//2`），偏差 >5% 会告警。
- **尺度对齐**：单目深度是相对的，而 loader 会用它反投影出初始点云。脚本用
  `α = median( d_loader / z_sparse )`（`d_loader = 0.4/(v/255)`，`z_sparse` 为稀疏点的相机空间 z）
  求尺度，然后把位姿平移乘 α，使点云与位姿同尺度。

### 2.3 `make_monodepth.py` —— Depth-Anything-V2 单目深度

```bash
# 默认：transformers 权重（走 hf-mirror，无需克隆仓库）
python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1 \
    --model depth-anything/Depth-Anything-V2-Base-hf --device auto

# 官方仓库后端（先用 SSH 克隆，见 环境安装配置说明.md）
python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1 \
    --backend official --dav2-repo ~/Depth-Anything-V2 --ckpt ~/ckpt/depth_anything_v2_vitb.pth

# 方向判反了时的兜底
python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1 --invert --overwrite
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend` | `hf` | `hf`=transformers 权重；`official`=官方仓库代码 |
| `--model` | `.../Depth-Anything-V2-Base-hf` | 也可用 `-Small-hf`（快）/`-Large-hf`（准） |
| `--direction` | `auto` | 用 `poses_work/obs.npz` 自动判定“输出是视差还是深度” |
| `--invert` | 关 | 强制反转方向判定 |
| `--norm-frames` `--norm-low/high` | 12 / 1% / 99% | 全局归一化区间（全局常数→跨帧尺度一致） |

产出规范（**踩过的坑，勿随意改**）：

- PNG 必须是 **RGB 三通道**：loader 写的是 `np.array(Image.open(p))[..., 0]`，L 模式会退化成取一列。
- `v ∈ [1,255]`，**不能出现 0**：loader 里 `depth = 0.4/(v/255)`，`v=0` 会得到 `inf`，污染初始点云。
- 数值越大 → 越近（逆深度）；loader 再取一次倒数得到“深度”（越大越远），与渲染出的 z 深度方向一致，满足 `train.py` 的 pearson 深度损失（单目损失尺度无关）。

### 2.4 `check_scene.py` —— 自检

```bash
python scripts/deepAndColmap/check_scene.py --scene data/endonerf/seq_1
python scripts/deepAndColmap/check_scene.py --scene data/endonerf/* --no-plot
```

检查项：三目录一致性 / `poses_bounds` 形状与 `R` 正交 / `hwf` 与图像分辨率一致 /
轨迹跳变 / SfM 覆盖率 / 主点偏差 / 深度通道与取值范围 / **几何一致性**
（loader 深度 vs 稀疏点 z：中位比值应 ≈1、相关性 > 0.5 —— 这条同时验证了相机约定与尺度 α）。
结论 `PASS / WARN / FAIL` 写入 `validate.json`，FAIL 时进程退出码为 1。

### 2.5 `make_configs.py` —— 生成训练配置

```bash
python scripts/deepAndColmap/make_configs.py --scene data/endonerf/seq_1 --iterations 30000
```

生成 `arguments/endonerf/seq_1.py`：官方 `pulling.py` 模板 + `mode='monocular'`。

---

## 3. 本数据集实测与预期

| 场景 | 源目录 | 帧数 | 帧号范围 |
|---|---|---|---|
| seq_1 | sequence_1 | 63 | 00000–00062 |
| seq_2 | sequence_2 | 42 | 00139–00180 |
| seq_3 | sequence_3 | 204 | 00181–00384 |
| seq_4 | sequence_4 | 135 | 00420–00554 |
| seq_5 | sequence_5 | 84 | 00578–00661 |
| seq_6 | sequence_6 | 32 | 00683–00714 |

- 图像 1000×1000 RGB；`data/image_k` 是冻结段代表帧，默认**不参与**（可用 `--extra-image` 并进某场景）。
- 段边界帧 MAD 16~23，与同序列相隔 30 帧的 MAD 33 同量级 → 看起来是同一段视频的连续片段，
  按你的选择仍按“每段一个场景”处理。
- seq_6 只有 32 帧，SfM 风险最高；若报“没有产出任何模型”，优先 `--matcher sequential` 或与相邻段合并。

### seq_1 实测结果（2026-09-22，跑通全流程）

| 项 | 结果 |
|---|---|
| SfM | 61/63 帧注册（**96.8%**），00000/00001 未注册被剔除；CPU 特征 17 s + 匹配 40 s + mapper 44 s |
| 内参 | COLMAP 优化后 `f = 312.48 px`（FOV≈116°，内镜广角）、主点正好在中心、k1=0 |
| 深度 | Depth-Anything-V2-Base（GPU 0.18 s/帧，63 帧 11 s）；方向自动判定 = `inverse`（与稀疏点 z 的相关性 **-0.857**） |
| 尺度对齐 | `α = 0.0916`，log 偏差中位 0.260，±20% 内 27.3%（单目相对深度 + 非刚性组织的正常水平） |
| 自检 | **WARN**：轨迹 00061→00062 跳变 31.9×（原图 MAD 24.6 vs 常规 12，**是真实快速运动**，非 SfM 崩） |
| 训练 | 300 迭代 39 s（8.0 it/s），初始点 200,362（受 `init_pts` 上限约束），无 OOM |
| 焦距 A/B | 固定 70° 焦距（±20% 内 24.0%）略差于优化焦距（27.3%）→ **保留 `--refine-focal 1`** |

---

## 4. 已知风险 / 后续

1. **无 GPU 时**：SfM 走 CPU（1000²×563 帧 exhaustive 预计 1~3 h），Depth-Anything 也走 CPU（ViT-B 约 2~4 s/帧）；
   训练必须挂 GPU。
2. 内镜弱纹理 + 非刚性形变 → SfM 可能只注册部分帧；`validate.json` 会给出覆盖率，<90% 会 WARN。
3. 占位 mask（全黑）→ frame 0 全图像素都会成为初始点；loader 已加 **20 万点上限**（`scene/endo_loader.py`
   的 `self.init_pts`，见 `环境安装配置说明.md` §6.2），1000×1000 下不再 OOM。
   真 mask 到位后：把 mask 图（白=器械）按同文件名放进 `masks/` 即可，**位姿与深度无需重算**。
4. COLMAP 稀疏点与帧图仅用于初始化 / 目检；训练用的 `points3d.ply` 由 loader 在 scene 根目录生成（每次训练覆盖）。
