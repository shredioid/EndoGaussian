# 数据处理脚本（scripts/）

本目录存放从原始视频 / 数据转换成 EndoNeRF 格式的工具脚本。

## 数据处理流程

1. **抽帧 + 裁剪**：`extract_frames.py`（可先用 `pick_quad.py` 确定四边形顶点）
2. **切分序列**：`split_sequences.py` —— 按"近乎完全相同的帧"（冻结段）切分：
   冻结段取 1 帧代表存入 `image/`，其余帧切成 `sequence_1..N`

## 当前脚本

### `extract_frames.py` —— MP4 抽帧 + 裁剪

把手术视频（MP4）抽成帧，并按需裁剪掉画面上的无关信息（文字栏、黑边、UI 等），输出到 `images/` 目录。

```bash
# 查看帮助
python scripts/extract_frames.py -h

# 抽帧 + 裁剪（示例：裁掉顶部 80px 的文字栏，保留 1280x720）
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images \
    --crop 0 80 1280 720 \
    --save-first

# 裁剪四边形区域（透视变换）：按 左上、右上、右下、左下 顺序给 4 个顶点
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images \
    --quad 960 0 1920 0 1920 1080 960 1080 --size 960 1080
```

### 四边形裁剪（`--quad`）

适合"有效区域不是正矩形、或带一点透视"的情况。用 `--quad X1 Y1 X2 Y2 X3 Y3 X4 Y4`
按 **左上、右上、右下、左下** 的顺序给 4 个顶点，脚本会做透视变换，把它校正成一个正立的矩形。

- `--size W H`：指定输出矩形的宽高；不传则按四边形边长自动估算。
- 如果只想保留画面右侧 50%，通常给一个近似梯形/矩形即可，例如宽 1920 的视频：
  `--quad 960 0 1920 0 1920 1080 960 1080`。

### `pick_quad.py` —— 可视化确定四边形顶点（推荐）

生成一个自包含网页，在帧上点选 4 个顶点，实时显示坐标并生成 `--quad` 命令：

```bash
# 从视频取第 0 帧生成选点网页
python scripts/pick_quad.py --video /mnt/t-1/video.mp4 --frame 0 --out pick_quad.html

# 或直接用一张帧图
python scripts/pick_quad.py --image first_frame.png --out pick_quad.html
```

打开生成的 `pick_quad.html`（VS Code 里右键 → Open Preview，或下载到本地浏览器），
按 **左上→右上→右下→左下** 顺序点 4 个点，点完直接复制页面生成的命令即可。

### `split_sequences.py` —— 按"（近乎）完全相同的帧"切分序列【核心】

新版数据处理流程的核心脚本，逻辑：

1. 逐帧比较相邻两帧的**平均像素差**，差值 ≤ `--tol` 视为"相同"
2. 连续相同的帧构成一个**冻结段**；间隔很近的冻结段会合并为**冻结区间**
3. 每个冻结区间取 1 帧代表（区间内第一帧）→ 存入 `image/`
4. 该冻结区间作为**分割点**，把序列切开
5. 其余帧按连续段存入 `sequence_1`、`sequence_2` …，**保留原始文件名**

输出结构（`<outdir>/` 下）：

    image/          # 每个冻结区间的 1 帧代表
    sequence_1/     # 如 00000.png ~ 00066.png
    sequence_2/     # 如 00139.png ~ 00164.png
    ...

```bash
# 先看统计（不写文件，推荐）
python scripts/split_sequences.py --input data/images_source --outdir data/split --dry-run

# 正式处理（推荐参数）
python scripts/split_sequences.py --input data/images_source --outdir data/split \
    --tol 0.5 --min-frozen 3 --merge-gap 0
```

参数：

- `--tol`：相邻帧视为"相同"的平均像素差阈值（默认 `0.5`；设 `0` 表示逐像素完全相同）。
- `--min-frozen`：冻结段最短帧数，短于该值不算分割点（默认 `3`）。
- `--merge-gap`：间隔 ≤ 该帧数的相邻冻结段合并为一个冻结区间（默认 `0`）。
- `--min-seq`：丢弃帧数小于该值的序列（默认 `1`）。
- `--dup-dir`：冻结代表帧目录名（默认 `image`）。
- `--dry-run`：只统计不写文件。

> ⚠️ **本数据集实测要点**（`data/images_source`，6302 帧）：
>
> 1. **没有逐像素完全相同**的相邻帧（0 处），冻结帧像素差在 0.01~0.1 之间，
>    所以必须用 `--tol 0.5` 这样的小容差才能识别。
> 2. **存在周期性重复帧**：`00002~00003`、`00008~00009`、`00014~00015` … 每 6 帧出现一次
>    （视频帧率转换痕迹），共 786 处，均为 2 帧长。它们是"重复帧"而非"冻结"，
>    若当作分割点会切出 790 段序列，因此用 `--min-frozen 3` 过滤掉。
> 3. 过滤后得到 **9 个冻结区间 → 10 段序列**，与手工划分结果吻合。

### 已废弃脚本

- `dedup_frames.py`（按阈值去重 + 重新编号）：已被 `split_sequences.py` 取代。
- `detect_jumps.py`（跳帧检测 / 切分）：新流程不再检测跳变。

**确定裁剪区域的小技巧**（无图形界面时）：

```bash
# 1. 查看视频分辨率
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height -of csv=p=0 /mnt/t-1/video.mp4

# 2. 导出第一帧，目测无关信息的位置
ffmpeg -i /mnt/t-1/video.mp4 -vframes 1 first_frame.png
```

也可以直接用 ffmpeg 一步完成抽帧 + 裁剪：

```bash
ffmpeg -i video.mp4 -vf "crop=W:H:X:Y" images/%05d.png
# crop=宽:高:左上角x:左上角y
```

## ⚠️ 重要提醒

1. **裁剪尽量对称 / 居中**：`scene/endo_loader.py` 把相机主点硬编码在图像中心
   `(W//2, H//2)`，只裁掉一侧会导致主点偏移、几何不准。
2. **记住裁剪后的 H、W**：后续生成 `poses_bounds.npy` 时需要用裁剪后的分辨率与焦距。
3. **输出文件名必须连续**：代码按文件名字典序读取，`00000.png, 00001.png, ...`
   要和位姿逐帧对应。

## EndoNeRF 完整数据格式

```
data/endonerf/你的场景名/
├── images/            # 原始帧（本脚本生成）
├── masks/             # 器械掩码（白色=器械，可用 GroundedSAM 生成）
├── depth/             # 双目模式深度（STTR）；单目模式则放 monodepth/（DepthAnything）
└── poses_bounds.npy   # 相机位姿（LLFF 格式，COLMAP / EndoNeRF SfM 生成）
```

> 待办：位姿 `poses_bounds.npy` 生成脚本、掩码 / 深度组织脚本将陆续补充到本目录。
