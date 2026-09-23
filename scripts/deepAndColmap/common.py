#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""deepAndColmap 公共工具库。

被下面几个脚本共用：

    build_scene_dirs.py   组织场景目录（images / masks 占位）
    make_monodepth.py     单目深度（Depth-Anything-V2）-> monodepth/
    make_poses.py         COLMAP SfM -> poses_bounds.npy（含尺度对齐）
    check_scene.py        一致性 / 几何自检
    make_configs.py       生成 arguments/endonerf/<scene>.py
    run_pipeline.py       一键串联

⚠️ 所有与 loader 对齐的常数都标了 “loader 对齐”，改动时请同步修改
   scene/endo_loader.py 与 scene/dataset_readers.py。
"""

import datetime
import json
import os
import shlex
import subprocess
import sys

import numpy as np

# COLMAP 4.x 的 *_matcher 会初始化 Qt（QGuiApplication），无显示环境下会直接 SIGABRT
# （qt.qpa.xcb: could not connect to display）。统一走 offscreen 平台插件。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# ------------------------------------------------------------------ 路径 / 常量
_HERE = os.path.dirname(os.path.abspath(__file__))              # scripts/deepAndColmap
REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))             # EndoGaussian/
DEFAULT_SRC_ROOT = os.path.join(REPO_ROOT, "data")              # 原始帧目录（sequence_k / image_k）
DEFAULT_OUT_ROOT = os.path.join(REPO_ROOT, "data", "endonerf")  # 场景输出根目录
DEFAULT_COLMAP = "/root/miniconda3/envs/colmap/bin/colmap"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# loader 对齐：scene/endo_loader.py 单目分支的硬编码系数
#     depth = 0.4 / (v / 255)      v 为 monodepth/*.png 的灰度值
MONO_DEPTH_CONST = 0.4
MONO_PNG_MIN = 1        # v 必须 > 0：v=0 会让 1/v 变成 inf，污染初始点云
MONO_PNG_MAX = 255


# ------------------------------------------------------------------ 日志
def _stamp():
    return datetime.datetime.now().strftime("%H:%M:%S")


def log(msg):
    print("[{}] {}".format(_stamp(), msg), flush=True)


def warn(msg):
    print("[{}] [WARN] {}".format(_stamp(), msg), flush=True)


def die(msg):
    raise SystemExit("[ERROR] {}".format(msg))


# ------------------------------------------------------------------ 基础 IO
def list_images(d):
    """目录内图像文件名（字典序），顺序即时间序。"""
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size            # (W, H)


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def rel(path):
    try:
        return os.path.relpath(path, REPO_ROOT)
    except ValueError:
        return path


# ------------------------------------------------------------------ 外部命令
def find_colmap(explicit=None):
    cands = [explicit, os.environ.get("COLMAP_BIN"), DEFAULT_COLMAP]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    from shutil import which
    w = which("colmap")
    if w:
        return w
    die("找不到 colmap 可执行文件。请用 --colmap 指定，或参考 环境安装配置说明.md 安装。")


def has_gpu():
    from shutil import which
    if which("nvidia-smi") is None:
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace", timeout=20)
        return out.returncode == 0 and "GPU" in (out.stdout or "")
    except Exception:
        return False


_COLMAP_HELP_CACHE = {}


def _colmap_help(colmap_exe, subcmd):
    key = (colmap_exe, subcmd)
    if key not in _COLMAP_HELP_CACHE:
        try:
            out = subprocess.run([colmap_exe, subcmd, "-h"], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace")
            _COLMAP_HELP_CACHE[key] = out.stdout or ""
        except Exception:
            _COLMAP_HELP_CACHE[key] = ""
    return _COLMAP_HELP_CACHE[key]


def colmap_option(colmap_exe, subcmd, candidates):
    """探测某个选项名在当前 COLMAP 版本里是否存在（兼容 3.x → 4.x 的改名）。

    例：GPU 开关在 3.x 是 --SiftExtraction.use_gpu / --SiftMatching.use_gpu，
        4.x 改成了 --FeatureExtraction.use_gpu / --FeatureMatching.use_gpu。
    返回第一个存在的选项名（不含 --），都不存在则返回 None。
    """
    help_text = _colmap_help(colmap_exe, subcmd)
    for name in candidates:
        if "--" + name in help_text:
            return name
    return None


def colmap_has_cuda(colmap_exe):
    """colmap 二进制本身是否带 GPU 支持（无 GPU 支持的 build 传 use_gpu=1 会直接报错）。"""
    try:
        out = subprocess.run([colmap_exe, "-h"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace")
        txt = (out.stdout or "") + (out.stderr or "")
        return "without GPU support" not in txt
    except Exception:
        return False


def run(cmd, cwd=None, log_path=None, dry_run=False):
    """执行外部命令（列表形式）。输出写入 log_path（追加），失败时打印尾部并退出。"""
    cmd = [str(c) for c in cmd]
    printable = " ".join(shlex.quote(c) for c in cmd)
    log("$ " + printable)
    if dry_run:
        return ""
    fout = None
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        fout = open(log_path, "a")
        fout.write("\n$ {}\n".format(printable))
        fout.flush()
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")   # 见文件顶部说明
    proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace")
    if fout is not None:
        fout.write(proc.stdout or "")
        fout.close()
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-30:])
        die("命令失败（exit {}）：\n{}\n--- 输出尾部 ---\n{}".format(proc.returncode, printable, tail))
    return proc.stdout or ""


# ------------------------------------------------------------------ PLY / numpy
def write_ply(path, xyz, rgb=None):
    """写二进制 PLY（open3d / plyfile 均可读）。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    if rgb is None:
        rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
    rgb = np.asarray(rgb)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    rec = np.zeros(xyz.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment generated by EndoGaussian/scripts/deepAndColmap\n"
              "element vertex {}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n").format(xyz.shape[0])
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
    return path


# ------------------------------------------------------------------ COLMAP 模型
def read_points3D_binary_with_ids(path):
    """自己读 points3D.bin，**保留 point3D id**。

    仓库自带的 scene/colmap_loader.read_points3D_binary 丢了 id、按文件顺序返回数组，
    而 image_undistorter 之后 id 可能有空洞 → 用 (id-1) 当索引会越界。
    """
    import struct
    ids, xyz, rgb = [], [], []
    with open(path, "rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            data = struct.unpack("<QdddBBBd", f.read(43))     # id, x, y, z, r, g, b, error
            ids.append(data[0]); xyz.append(data[1:4]); rgb.append(data[4:7])
            track_length = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * track_length)                          # 跳过 track
    return (np.asarray(ids, dtype=np.int64),
            np.asarray(xyz, dtype=np.float64).reshape(-1, 3),
            np.asarray(rgb, dtype=np.uint8).reshape(-1, 3))


def load_colmap_model(model_dir):
    """读取 COLMAP 二进制模型（复用仓库自带 scene/colmap_loader.py，不额外依赖 pycolmap）。

    返回 dict:
      cameras  : {camera_id: {"model", "width", "height", "params"}}
      images   : {name: {"id", "camera_id", "qvec", "tvec",
                         "R_w2c", "t_w2c", "R_c2w", "t_c2w", "xys", "pids"}}
      points3D : (M,3) float  点云（COLMAP 单位）
      points3D_rgb : (M,3) uint8
    """
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from scene.colmap_loader import (read_extrinsics_binary, read_intrinsics_binary,
                                     qvec2rotmat)

    cam_bin = os.path.join(model_dir, "cameras.bin")
    img_bin = os.path.join(model_dir, "images.bin")
    if not (os.path.exists(cam_bin) and os.path.exists(img_bin)):
        die("COLMAP 模型不完整（缺少 cameras.bin / images.bin）：{}".format(model_dir))

    cams_raw = read_intrinsics_binary(cam_bin)
    imgs_raw = read_extrinsics_binary(img_bin)
    cameras = {cid: {"model": c.model, "width": int(c.width), "height": int(c.height),
                     "params": np.asarray(c.params, dtype=np.float64).tolist()}
               for cid, c in cams_raw.items()}

    images = {}
    for _, im in imgs_raw.items():
        R_w2c = qvec2rotmat(im.qvec)
        R_c2w = R_w2c.T
        t_c2w = -R_c2w.dot(np.asarray(im.tvec, dtype=np.float64))
        images[im.name] = {
            "id": int(im.id), "camera_id": int(im.camera_id),
            "qvec": np.asarray(im.qvec, dtype=np.float64),
            "tvec": np.asarray(im.tvec, dtype=np.float64),
            "R_w2c": R_w2c, "t_w2c": np.asarray(im.tvec, dtype=np.float64),
            "R_c2w": R_c2w, "t_c2w": t_c2w,
            "xys": np.asarray(im.xys, dtype=np.float64).reshape(-1, 2),
            "pids": np.asarray(im.point3D_ids, dtype=np.int64).reshape(-1),
        }

    xyz = rgb = ids = None
    pts_bin = os.path.join(model_dir, "points3D.bin")
    if os.path.exists(pts_bin):
        ids, xyz, rgb = read_points3D_binary_with_ids(pts_bin)

    return {"cameras": cameras, "images": images, "points3D": xyz,
            "points3D_rgb": rgb, "points3D_ids": ids}


def intrinsics_from_camera(cam):
    """把 COLMAP 相机模型解析成 {model, fx, fy, cx, cy, dist}。"""
    model = cam["model"]
    p = list(cam["params"])
    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]; cx, cy = p[1], p[2]; dist = []
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]; dist = []
    elif model == "SIMPLE_RADIAL":
        fx = fy = p[0]; cx, cy = p[1], p[2]; dist = p[3:4]
    elif model == "RADIAL":
        fx = fy = p[0]; cx, cy = p[1], p[2]; dist = p[3:5]
    elif model == "OPENCV":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]; dist = p[4:8]
    else:
        die("暂不支持的 COLMAP 相机模型：{}（请用 SIMPLE_RADIAL / OPENCV / PINHOLE）".format(model))
    return {"model": model, "fx": float(fx), "fy": float(fy),
            "cx": float(cx), "cy": float(cy), "dist": [float(v) for v in dist]}


def camera_params_from_fov(model, width, height, fov_deg):
    """按给定 FOV 生成 COLMAP --ImageReader.camera_params 字符串（主点取图像中心、畸变置 0）。"""
    f = (width / 2.0) / np.tan(np.deg2rad(float(fov_deg)) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    if model == "SIMPLE_RADIAL":
        vals = [f, cx, cy, 0.0]
    elif model == "OPENCV":
        vals = [f, f, cx, cy, 0.0, 0.0, 0.0, 0.0]
    elif model == "SIMPLE_PINHOLE":
        vals = [f, cx, cy]
    elif model == "PINHOLE":
        vals = [f, f, cx, cy]
    else:
        die("camera_params 未适配的模型：{}".format(model))
    return ",".join("{:.6f}".format(v) for v in vals), f


def find_model_dir(sparse_root):
    """在 COLMAP 输出目录里找出点最多的模型目录（兼容 sparse/0 与 sparse/ 直放两种布局）。"""
    cands = []
    if os.path.isdir(sparse_root):
        if os.path.exists(os.path.join(sparse_root, "images.bin")):
            cands.append(sparse_root)
        for sub in sorted(os.listdir(sparse_root)):
            d = os.path.join(sparse_root, sub)
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "images.bin")):
                cands.append(d)
    best, best_n = None, -1
    for d in cands:
        try:
            n = len(load_colmap_model(d)["images"])
        except SystemExit:
            continue
        if n > best_n:
            best, best_n = d, n
    return best, best_n


# ------------------------------------------------------------------ 旋转插值
def rotmat2quat(R):
    """R -> 四元数 (w, x, y, z)。"""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                      (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                      (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                      0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                      (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def quat2rotmat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def slerp(q0, q1, t):
    q0 = np.asarray(q0, dtype=np.float64); q1 = np.asarray(q1, dtype=np.float64)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    q = (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


def interp_c2w(pose_a, pose_b, t):
    """cam2world 位姿线性插值：旋转 slerp，(R, t) -> (R, t)。"""
    Ra, ta = pose_a
    Rb, tb = pose_b
    R = quat2rotmat(slerp(rotmat2quat(Ra), rotmat2quat(Rb), t))
    return R, (1.0 - t) * ta + t * tb


# ------------------------------------------------------------------ 场景命名
def default_scene_name(seq_dir_name):
    """sequence_3 -> seq_3；其它名字原样（把非法字符换成下划线）。"""
    name = seq_dir_name
    if name.startswith("sequence_"):
        name = "seq_" + name[len("sequence_"):]
    return "".join(c if (c.isalnum() or c in "_-.") else "_" for c in name)


def resolve_scene_paths(out_root, scene_names):
    return [os.path.join(out_root, s) for s in scene_names]
