#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检测并去除视频 / 帧序列中的冻结（重复）帧。

为什么需要：视频里长时间画面冻结（连续帧内容几乎相同）会造成
  - 时间维度冗余：相同画面被分配多个时间戳，形变网络要学"这段时间不动"，浪费容量；
  - 数据不平衡：冻结段帧过多，训练过度拟合静止段；
  - SfM 位姿估计可能出现退化/重复位姿，甚至在跳变处跟踪失败。

用法：
  # 从视频去重后抽帧
  python scripts/dedup_frames.py --video /mnt/t-1/video.mp4 \
      --outdir data/endonerf/scene/images --thresh 1.0

  # 从已有帧目录去重
  python scripts/dedup_frames.py --input images --outdir images_dedup --thresh 1.0

参数：
  --thresh       帧间平均绝对差阈值（0~255）。帧与"上一保留帧"差异小于该值 → 判定冻结丢弃。
                 完全相同的帧 diff=0；轻微压缩噪声通常 < 2。建议 0.5~2.0。
  --min-interval 至少每隔 N 帧强制保留 1 帧（0 表示关闭保护），防止阈值过大把慢动作误删。
"""

import argparse
import os

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="去重冻结帧")
    p.add_argument("--video", "-v", help="输入 MP4 路径")
    p.add_argument("--input", "-i", help="或输入帧目录（PNG/JPG/BMP）")
    p.add_argument("--outdir", "-o", required=True, help="输出去重后的帧目录")
    p.add_argument("--thresh", type=float, default=1.0,
                   help="帧间平均绝对差阈值（0~255），小于该值视为冻结")
    p.add_argument("--min-interval", type=int, default=0,
                   help="至少每隔 N 帧强制保留 1 帧（0 关闭保护）")
    return p.parse_args()


def frame_iter(args):
    """逐帧生成器，返回 (帧序号, BGR 图像)。"""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield idx, frame
            idx += 1
        cap.release()
    elif args.input:
        files = sorted(f for f in os.listdir(args.input)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for i, f in enumerate(files):
            frame = cv2.imread(os.path.join(args.input, f))
            if frame is None:
                continue
            yield i, frame
    else:
        raise SystemExit("请提供 --video 或 --input")


def frame_diff(a, b):
    """两张图之间的平均绝对差（0~255）。"""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    last_kept_frame = None
    last_kept_idx = None
    kept = 0
    dropped = 0
    total = 0

    for idx, frame in frame_iter(args):
        total += 1
        keep = False

        if last_kept_frame is None:
            keep = True
        else:
            diff = frame_diff(frame, last_kept_frame)
            if diff >= args.thresh:
                keep = True
            elif args.min_interval > 0 and (idx - last_kept_idx) >= args.min_interval:
                keep = True

        if keep:
            out_path = os.path.join(args.outdir, f"{kept:05d}.png")
            cv2.imwrite(out_path, frame)
            last_kept_frame = frame
            last_kept_idx = idx
            kept += 1
        else:
            dropped += 1

    ratio = dropped / max(total, 1) * 100
    print(f"总帧数 {total}，保留 {kept}，丢弃冻结帧 {dropped}（{ratio:.1f}%）")
    print(f"输出目录: {args.outdir}")


if __name__ == "__main__":
    main()
