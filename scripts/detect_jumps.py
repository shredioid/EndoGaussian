#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检测视频 / 帧序列中的"跳帧"（画面突变、镜头切换、丢帧造成的跳变）。

为什么需要：跳帧会破坏相邻帧之间的视觉重叠，导致 SfM（COLMAP）特征匹配 / 跟踪失败、
重建断裂；同时时间戳与实际运动不对应，影响时序建模。

默认用 ORB 特征匹配来判断：相邻两帧能匹配上的特征点数量。
正常帧之间通常有几百个匹配点；跳变处几乎匹配不上（趋近于 0）。
这比"像素差"更能区分「场景跳变」和「正常组织形变 / 运动」。

建议流程：先用 dedup_frames.py 去冻结帧，再用本脚本检测跳变点。

用法：
  # 特征匹配法（默认，推荐）：好匹配数 < 0.1×中位数 或 < 5 视为跳变
  python scripts/detect_jumps.py --input images

  # 从视频检测
  python scripts/detect_jumps.py --video /mnt/t-1/video.mp4

  # 在跳变点切分，丢弃小段，只保留主段训练
  python scripts/detect_jumps.py --input images --split --outdir segments --min-seg 10

  # 传统像素差法（速度更快，但区分度较差）
  python scripts/detect_jumps.py --input images --method pixel --pix-ratio 3.0

参数：
  --method        检测方法：feature=ORB 特征匹配（默认），pixel=像素差
  --max-features  ORB 每帧特征点数（默认 1000）
  --min-matches   特征匹配法绝对阈值：好匹配数低于该值视为跳变（默认 5）
  --match-ratio   特征匹配法相对阈值：好匹配数 < 该值 × 中位数 视为跳变（默认 0.1）
  --pix-ratio     像素差法相对阈值（默认 3.0）
  --pix-thresh    像素差法绝对阈值（0~255，0 关闭）
  --split         在跳变点切分并保存各连续段
  --min-seg       切分时丢弃帧数小于该值的段（默认 1）
"""

import argparse
import os

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="检测跳帧")
    p.add_argument("--video", "-v", help="输入 MP4 路径")
    p.add_argument("--input", "-i", help="或输入帧目录（PNG/JPG/BMP）")
    p.add_argument("--outdir", "-o", default="segments", help="--split 时的输出根目录")
    p.add_argument("--method", choices=["feature", "pixel"], default="feature",
                   help="检测方法：feature=ORB 特征匹配（默认），pixel=像素差")
    p.add_argument("--max-features", type=int, default=1000, help="ORB 每帧特征点数")
    p.add_argument("--min-matches", type=float, default=5.0,
                   help="特征匹配法绝对阈值：好匹配数低于该值视为跳变")
    p.add_argument("--match-ratio", type=float, default=0.1,
                   help="特征匹配法相对阈值：好匹配数 < 该值 × 中位数 视为跳变")
    p.add_argument("--pix-ratio", type=float, default=3.0, help="像素差法相对阈值")
    p.add_argument("--pix-thresh", type=float, default=0.0, help="像素差法绝对阈值（0 关闭）")
    p.add_argument("--split", action="store_true", help="在跳变点切分并保存各段")
    p.add_argument("--min-seg", type=int, default=1, help="切分时丢弃小于该帧数的段")
    return p.parse_args()


def load_frames(args):
    frames = []
    if args.video:
        cap = cv2.VideoCapture(args.video)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
    elif args.input:
        files = sorted(f for f in os.listdir(args.input)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for f in files:
            frame = cv2.imread(os.path.join(args.input, f))
            if frame is None:
                continue
            frames.append(frame)
    else:
        raise SystemExit("请提供 --video 或 --input")
    return frames


def frame_diff(a, b):
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


class FeatureMatcher:
    """基于 ORB 特征匹配，返回相邻两帧的好匹配数量。"""

    def __init__(self, max_features=1000):
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def good_matches(self, a, b):
        kp1, des1 = self.orb.detectAndCompute(a, None)
        kp2, des2 = self.orb.detectAndCompute(b, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            return 0
        m = self.bf.knnMatch(des1, des2, k=2)
        return sum(1 for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance)


def save_segment(frames, start, end, seg_id, args):
    length = end - start
    if length < args.min_seg:
        print(f"  丢弃段 seg_{seg_id:04d}（帧 {start}~{end - 1}，共 {length} 帧，小于 min-seg）")
        return
    out_dir = os.path.join(args.outdir, f"seg_{seg_id:04d}")
    os.makedirs(out_dir, exist_ok=True)
    for j, idx in enumerate(range(start, end)):
        cv2.imwrite(os.path.join(out_dir, f"{j:05d}.png"), frames[idx])
    print(f"  保存段 seg_{seg_id:04d}：帧 {start}~{end - 1}，共 {length} 帧 → {out_dir}")


def main():
    args = parse_args()
    frames = load_frames(args)
    n = len(frames)
    if n < 2:
        raise SystemExit(f"帧数不足（{n}），无法检测跳变")

    if args.method == "feature":
        matcher = FeatureMatcher(args.max_features)
        print(f"使用 ORB 特征匹配（max_features={args.max_features}），逐帧计算好匹配数…")
        scores = [matcher.good_matches(frames[i], frames[i + 1]) for i in range(n - 1)]
        arr = np.array(scores, dtype=float)
        med = float(np.median(arr))
        print(f"好匹配数统计：中位数={med:.0f}，均值={arr.mean():.0f}，最小={arr.min():.0f}")
        threshold = max(args.min_matches, args.match_ratio * med)
        boundaries = [i for i, s in enumerate(scores) if s < threshold]
        detail = lambda i: f"matches={scores[i]}"
    else:
        diffs = [frame_diff(frames[i], frames[i + 1]) for i in range(n - 1)]
        arr = np.array(diffs)
        med = float(np.median(arr))
        print(f"总帧数 {n}，相邻帧差异统计：中位数={med:.2f}，均值={arr.mean():.2f}，最大={arr.max():.2f}")
        threshold = args.pix_ratio * med
        if args.pix_thresh > 0:
            threshold = max(threshold, args.pix_thresh)
        threshold = max(threshold, 1.0)
        boundaries = [i for i, d in enumerate(diffs) if d >= threshold]
        detail = lambda i: f"diff={diffs[i]:.2f}"

    if boundaries:
        print(f"检测到 {len(boundaries)} 个跳变边界（帧 k → k+1）：")
        for b in boundaries:
            print(f"  跳变: 帧 {b} → {b + 1}  ({detail(b)})")
    else:
        print("未检测到明显跳变。")

    if not args.split:
        return

    cut_points = [b + 1 for b in boundaries]  # 新段的起始帧
    seg_start = 0
    seg_id = 0
    for cut in cut_points + [n]:
        save_segment(frames, seg_start, cut, seg_id, args)
        seg_id += 1
        seg_start = cut


if __name__ == "__main__":
    main()
