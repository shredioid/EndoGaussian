#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单目深度：Depth-Anything-V2 → <scene>/monodepth/*.png

产物约定（与 scene/endo_loader.py 单目分支严格对齐）：
    PNG 必须是 **RGB 三通道**（loader 里写的是 `np.array(Image.open(p))[..., 0]`，
    L 模式会退化成取一列 → 形状错乱），三通道同值；
    灰度 v ∈ [1, 255]（**不能为 0**：loader 里 depth = 0.4/(v/255)，v=0 会得到 inf）；
    v 越大 → 越近（逆深度/视差），loader 会再取一次倒数变成“深度”（越大越远），
    与 rasterizer 渲染出的 z 深度方向一致，满足 train.py 的 pearson 深度损失。

方向判定（--direction auto，默认）：
    用 make_poses.py 生成的 poses_work/obs.npz（每个 2D 观测的相机空间 z）与模型输出
    做相关：corr(输出, z) < 0 说明输出本身就是视差（近=大）→ 直接用；
    否则说明输出是深度（近=小）→ 取倒数。判定结果写入 monodepth_meta.json。

归一化：先对抽样帧做一次预扫描，取逆深度的 low/high 分位数作为**全局**线性映射区间
    （全局常数保证跨帧尺度一致，否则后面的位姿-深度尺度对齐会失效）。

用法：
    python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1
    python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1 \
        --model depth-anything/Depth-Anything-V2-Small-hf --device cpu

    # 官方仓库后端（需先用 SSH 克隆，见 环境安装配置说明.md）
    python scripts/deepAndColmap/make_monodepth.py --scene data/endonerf/seq_1 \
        --backend official --dav2-repo ~/Depth-Anything-V2 --ckpt ~/ckpt/depth_anything_v2_vitb.pth
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

from PIL import Image   # noqa: E402

HF_MODELS = {
    "vits": "depth-anything/Depth-Anything-V2-Small-hf",
    "vitb": "depth-anything/Depth-Anything-V2-Base-hf",
    "vitl": "depth-anything/Depth-Anything-V2-Large-hf",
}

DAV2_CFG = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1536]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def parse_args():
    p = argparse.ArgumentParser(description="Depth-Anything-V2 生成 monodepth/")
    p.add_argument("--scene", nargs="+", required=True, help="场景目录（含 images/）")
    p.add_argument("--backend", choices=["hf", "official"], default="hf",
                   help="hf: transformers 版权重（默认，无需克隆仓库）；official: 官方仓库代码")
    p.add_argument("--model", default="depth-anything/Depth-Anything-V2-Base-hf",
                   help="--backend hf 的 HF 模型 id")
    p.add_argument("--dav2-repo", default="", help="--backend official 的官方仓库路径")
    p.add_argument("--ckpt", default="", help="--backend official 的 .pth 权重路径")
    p.add_argument("--encoder", default="vitb", choices=list(DAV2_CFG), help="--backend official 的编码器")
    p.add_argument("--hf-endpoint", default=C.DEFAULT_HF_ENDPOINT, help="HF 镜像（默认 hf-mirror）")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--direction", default="auto", choices=["auto", "inverse", "relative"],
                   help="auto: 用 obs.npz 自动判定；inverse: 输出即视差（近=大）；relative: 输出是深度")
    p.add_argument("--invert", action="store_true",
                   help="强制反转方向判定（auto 判反了、或没有 obs.npz 时的兜底开关）")
    p.add_argument("--norm-frames", type=int, default=12, help="归一化预扫描的抽样帧数")
    p.add_argument("--norm-low", type=float, default=1.0, help="逆深度归一化低分位（%）")
    p.add_argument("--norm-high", type=float, default=99.0, help="逆深度归一化高分位（%）")
    p.add_argument("--pixel-stride", type=int, default=4, help="预扫描时的像素抽样步长")
    p.add_argument("--infer-size", type=int, default=518, help="--backend official 的推理尺寸")
    p.add_argument("--out-subdir", default="monodepth", help="输出子目录名")
    p.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧（调试用）")
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在的深度图")
    return p.parse_args()


# ------------------------------------------------------------------ 模型
def pick_device(args):
    if args.device != "auto":
        return args.device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_backend(args, device):
    """返回 (infer_fn, 描述)，infer_fn(PIL RGB) -> HxW float32。"""
    if args.backend == "hf":
        os.environ.setdefault("HF_ENDPOINT", args.hf_endpoint)   # 必须在 import transformers 之前设置
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        C.log("加载 HF 深度模型 {}（device={}）…".format(args.model, device))
        proc = AutoImageProcessor.from_pretrained(args.model)
        model = AutoModelForDepthEstimation.from_pretrained(args.model).to(device).eval()
        interp = torch.nn.functional.interpolate

        def infer(img):
            inputs = proc(images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            pred = out.predicted_depth
            if pred.dim() == 2:
                pred = pred[None]
            pred = interp(pred[:, None].float(), size=(img.height, img.width),
                          mode="bilinear", align_corners=False)[:, 0]
            return pred[0].detach().cpu().numpy().astype(np.float32)

        return infer, "hf:{}".format(args.model)

    # ---- official
    if not args.dav2_repo or not args.ckpt:
        C.die("--backend official 需要同时提供 --dav2-repo 与 --ckpt（见 环境安装配置说明.md）")
    if not os.path.isdir(args.dav2_repo):
        C.die("官方仓库路径不存在：{}".format(args.dav2_repo))
    if not os.path.isfile(args.ckpt):
        C.die("权重路径不存在：{}".format(args.ckpt))
    import cv2
    import torch
    sys.path.insert(0, args.dav2_repo)
    from depth_anything_v2.dpt import DepthAnythingV2
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    C.log("加载官方 Depth-Anything-V2 {}（device={}）…".format(args.encoder, device))
    model = DepthAnythingV2(**DAV2_CFG[args.encoder])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model = model.to(device).eval()

    def infer(img):
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        with torch.no_grad():
            depth = model.infer_image(bgr, args.infer_size)
        return np.asarray(depth, dtype=np.float32)

    return infer, "official:{}".format(args.encoder)


# ------------------------------------------------------------------ 方向判定
def detect_direction(scene, raw_of, frames, args):
    """用 poses_work/obs.npz 判定模型输出是视差还是深度。返回 (direction, info)。"""
    obs_path = os.path.join(scene, "poses_work", "obs.npz")
    info = {"source": None, "corr": None, "n": 0}
    if args.direction != "auto":
        return args.direction, info
    if not os.path.exists(obs_path):
        C.warn("没有 {}，无法自动判定方向 → 按 Depth-Anything-V2 默认语义（输出为视差）"
               "处理；若深度方向反了，重跑时加 --invert".format(C.rel(obs_path)))
        return "inverse", info

    obs = np.load(obs_path, allow_pickle=True)
    names, xs, ys, zs = obs["names"], obs["x"], obs["y"], obs["z"]
    name_to_idx = {n: i for i, n in enumerate(frames)}
    keys = list(name_to_idx.keys())
    order = np.argsort([-int((names == k).sum()) for k in keys])[:6]   # 取观测最多的 6 帧
    rs, zd = [], []
    for oi in order:
        k = keys[oi]
        if k not in raw_of:
            continue
        sel = np.where(names == k)[0]
        if sel.size < 50:
            continue
        raw = raw_of[k]
        h, w = raw.shape
        x = np.round(xs[sel]).astype(int); y = np.round(ys[sel]).astype(int)
        m = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (zs[sel] > 0)
        if m.sum() < 50:
            continue
        rs.append(raw[y[m], x[m]]); zd.append(zs[sel][m])
    if not rs:
        C.warn("obs.npz 可用观测太少，跳过方向判定（按视差处理）")
        return "inverse", info
    r = np.concatenate(rs); z = np.concatenate(zd)
    keep = (z > np.percentile(z, 2)) & (z < np.percentile(z, 98)) & np.isfinite(r)
    r, z = r[keep], z[keep]
    corr = float(np.corrcoef(r, z)[0, 1]) if r.size > 10 else 0.0
    info.update({"source": C.rel(obs_path), "corr": corr, "n": int(r.size)})
    if abs(corr) < 0.15:
        C.warn("模型输出与稀疏点深度相关性过低（corr={:.3f}），按视差处理".format(corr))
        return "inverse", info
    return ("inverse" if corr < 0 else "relative"), info


# ------------------------------------------------------------------ 主流程
def process_scene(scene, args, infer, device, backend_desc):
    img_dir = os.path.join(scene, "images")
    out_dir = os.path.join(scene, args.out_subdir)
    frames = C.list_images(img_dir)
    if not frames:
        C.die("{} 下没有图像".format(img_dir))
    if args.max_frames:
        frames = frames[:args.max_frames]
    if os.path.isdir(out_dir) and C.list_images(out_dir) and not args.overwrite:
        C.die("{} 已有深度图，加 --overwrite 覆盖".format(C.rel(out_dir)))
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1) 预扫描：抽样帧 + 逆深度分位数 ----
    step = max(1, len(frames) // max(1, args.norm_frames))
    sample = frames[::step][:max(1, args.norm_frames)]
    C.log("归一化预扫描 {} 帧…".format(len(sample)))
    raw_of = {}
    for f in sample:
        raw_of[f] = infer(Image.open(os.path.join(img_dir, f)).convert("RGB"))

    direction, dir_info = detect_direction(scene, raw_of, frames, args)
    if args.invert:
        direction = "relative" if direction == "inverse" else "inverse"
        C.log("按 --invert 强制方向：{}".format(direction))
    C.log("方向判定：{}（{}）".format(direction, dir_info))

    def to_inverse(raw):
        if direction == "relative":
            return 1.0 / np.maximum(raw, 1e-6)
        return raw

    vals = []
    for f in sample:
        r = to_inverse(raw_of[f])
        vals.append(r[::args.pixel_stride, ::args.pixel_stride].reshape(-1))
    vals = np.concatenate(vals)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        C.die("逆深度全为无效值，检查模型/方向设置")
    lo = float(np.percentile(vals, args.norm_low))
    hi = float(np.percentile(vals, args.norm_high))
    if not (hi > lo):
        lo, hi = float(vals.min()), float(vals.max() + 1e-6)
    C.log("全局归一化区间：逆深度 [{:.6g}, {:.6g}]（{}/{:.1f} 分位）".format(lo, hi, args.norm_low, args.norm_high))

    # ---- 2) 主流程：逐帧推理 + 映射到 [1,255] ----
    stats = []
    t0 = time.time()
    for i, f in enumerate(frames):
        if f in raw_of:
            raw = raw_of.pop(f)
        else:
            raw = infer(Image.open(os.path.join(img_dir, f)).convert("RGB"))
        r = to_inverse(raw)
        rn = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
        v = np.clip(np.round(1.0 + rn * (C.MONO_PNG_MAX - C.MONO_PNG_MIN)), 1, 255).astype(np.uint8)
        # loader 用 [..., 0] 取通道，必须写 RGB
        Image.fromarray(v, mode="L").convert("RGB").save(os.path.join(out_dir, f))
        stats.append({"frame": f, "v_mean": float(v.mean()), "v_min": int(v.min()),
                      "v_max": int(v.max()), "zero_pixels": int((v == 0).sum())})
        if (i + 1) % 20 == 0 or i + 1 == len(frames):
            dt = time.time() - t0
            C.log("  {}/{} 帧（{:.1f}s，{:.2f}s/帧）".format(i + 1, len(frames), dt, dt / (i + 1)))

    meta = {
        "scene": os.path.basename(scene.rstrip("/")),
        "backend": backend_desc,
        "device": device,
        "direction": direction,
        "invert": bool(args.invert),
        "direction_info": dir_info,
        "norm": {"low_percentile": args.norm_low, "high_percentile": args.norm_high,
                 "inverse_lo": lo, "inverse_hi": hi, "unit": "Depth-Anything-V2 相对逆深度"},
        "loader_const": C.MONO_DEPTH_CONST,
        "loader_formula": "depth = loader_const / (v/255)  # scene/endo_loader.py 单目分支",
        "num_frames": len(frames),
        "png_mode": "RGB(三通道同值)",
        "stats": stats,
    }
    C.write_json(os.path.join(scene, "monodepth_meta.json"), meta)
    zero_frames = [s["frame"] for s in stats if s["zero_pixels"] > 0]
    if zero_frames:
        C.warn("有 {} 帧出现 v=0（会让 loader 算出 inf）：{}".format(len(zero_frames), zero_frames[:5]))
    C.log("完成 {}：{} 帧 → {}".format(os.path.basename(scene.rstrip("/")), len(frames), C.rel(out_dir)))


def main():
    args = parse_args()
    device = pick_device(args)
    infer, desc = load_backend(args, device)
    for scene in args.scene:
        process_scene(scene, args, infer, device, desc)


if __name__ == "__main__":
    main()
