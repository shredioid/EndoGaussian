#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 MP4 视频抽帧并裁剪，输出为 EndoNeRF 格式的 images/ 目录。

用法示例
--------
# 全部抽帧，不裁剪
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images

# 裁掉顶部文字栏：保留区域左上角 (0, 80)，宽 1280 高 720
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images --crop 0 80 1280 720

# 裁剪四边形区域（按 左上、右上、右下、左下 顺序给 4 个顶点），透视变换成矩形
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images \
    --quad 960 0 1920 0 1920 1080 960 1080 --size 960 1080

# 每隔 5 帧抽 1 帧（抽稀）
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images --stride 5

# 只处理第 100 到 500 帧
python scripts/extract_frames.py --video /mnt/t-1/video.mp4 \
    --outdir data/endonerf/my_scene/images --start 100 --end 500

参数说明
--------
--crop X Y W H  保留矩形区域：左上角坐标 (X, Y)，宽 W，高 H
--quad X1 Y1 X2 Y2 X3 Y3 X4 Y4
                保留四边形区域：按 左上、右上、右下、左下 顺序给出 4 个顶点，
                脚本会做透视变换，把该四边形裁成正立的矩形
--size W H      --quad 输出矩形的宽高；不传则按四边形边长自动计算
--stride N      每隔 N 帧抽 1 帧（默认 1，即逐帧导出）
--start/--end   只处理 [start, end) 区间内的帧
--save-first    额外把第一帧存为 first_frame.png，便于目测确定裁剪区域
--crop 与 --quad 二选一，都不传则原图逐帧导出
"""

import argparse
import os

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="MP4 抽帧 + 裁剪")
    parser.add_argument("--video", "-v", required=True, help="输入 MP4 路径")
    parser.add_argument("--outdir", "-o", required=True,
                        help="输出目录，例如 data/endonerf/scene/images")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="保留矩形区域：左上角 X Y，宽 W 高 H")
    parser.add_argument("--quad", nargs=8, type=int,
                        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
                        help="保留四边形区域：左上、右上、右下、左下 4 个顶点，透视变换成矩形")
    parser.add_argument("--size", nargs=2, type=int, metavar=("W", "H"),
                        help="--quad 输出矩形的宽高；不传则按四边形边长自动计算")
    parser.add_argument("--stride", type=int, default=1, help="每隔 N 帧抽 1 帧")
    parser.add_argument("--start", type=int, default=0, help="起始帧（含）")
    parser.add_argument("--end", type=int, default=None, help="结束帧（不含）")
    parser.add_argument("--save-first", action="store_true",
                        help="额外保存第一帧 first_frame.png，用于确定裁剪区域")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {args.video}")

    if args.crop and args.quad:
        raise SystemExit("--crop 与 --quad 只能二选一")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息: fps={fps:.2f}, total_frames={total}")
    print(f"裁剪: {args.quad and '四边形' or (args.crop and '矩形' or '无')}, stride={args.stride}")

    # 用第一帧校验裁剪区域是否越界
    _, first = cap.read()
    if first is None:
        raise SystemExit("无法读取视频第一帧")
    h, w = first.shape[:2]

    warp_matrix = None
    out_w = out_h = 0
    if args.quad:
        pts = np.array(args.quad, dtype=np.float32).reshape(4, 2)
        if (pts < 0).any() or (pts[:, 0] > w).any() or (pts[:, 1] > h).any():
            print(f"警告: 四边形顶点 {args.quad} 超出画面尺寸 ({w}x{h})")
        tl, tr, br, bl = pts
        if args.size:
            out_w, out_h = args.size
        else:
            out_w = int(round((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2))
            out_h = int(round((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2))
        dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                       dtype=np.float32)
        warp_matrix = cv2.getPerspectiveTransform(pts, dst)
        print(f"四边形 → 输出矩形 {out_w}x{out_h}")
    elif args.crop:
        x, y, cw, ch = args.crop
        if x < 0 or y < 0 or x + cw > w or y + ch > h:
            print(f"警告: 裁剪区域 {args.crop} 超出画面尺寸 ({w}x{h})，将自动截断")

    # 重置到开头
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    saved = 0
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx < args.start or (args.end is not None and frame_idx >= args.end):
            frame_idx += 1
            continue

        if args.save_first and saved == 0:
            parent = os.path.dirname(args.outdir.rstrip("/")) or "."
            first_path = os.path.join(parent, "first_frame.png")
            cv2.imwrite(first_path, frame)
            print(f"已保存第一帧 → {first_path}")

        if (frame_idx - args.start) % args.stride == 0:
            if args.quad:
                frame = cv2.warpPerspective(frame, warp_matrix, (out_w, out_h))
            elif args.crop:
                x, y, cw, ch = args.crop
                frame = frame[y:y + ch, x:x + cw]
            out_path = os.path.join(args.outdir, f"{saved:05d}.png")
            cv2.imwrite(out_path, frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"完成: 共导出 {saved} 帧 → {args.outdir}")


if __name__ == "__main__":
    main()
