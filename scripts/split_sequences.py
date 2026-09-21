#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按"（近乎）完全相同的帧"切分序列 —— 新版数据处理流程核心脚本。

处理逻辑：
  1. 抽帧（用 extract_frames.py，逻辑不变）
  2. 逐帧比较相邻两帧的平均像素差；差值 ≤ --tol 视为"相同"
  3. 连续相同的帧构成一个"冻结段"：
       - 从该段取 1 帧代表（段内第一帧）→ 存入 <outdir>/image/
       - 该冻结段作为分割点，把序列切开
  4. 其余帧按连续段依次存入 <outdir>/sequence_1, sequence_2, ...
     序列内帧**保留原始文件名**（如 sequence_2 从 00139.png 开始）

输出结构：
  <outdir>/
  ├── image/          # 每个冻结段的 1 帧代表（保留原始文件名）
  ├── sequence_1/
  ├── sequence_2/
  └── ...

用法：
  # 先看统计（不写文件，推荐）
  python scripts/split_sequences.py --input data/images_source --outdir data/split --dry-run

  # 正式处理
  python scripts/split_sequences.py --input data/images_source --outdir data/split --tol 0.5

参数：
  --tol        相邻帧视为"相同"的平均像素差阈值（默认 0.5；设 0 表示逐像素完全相同）
  --min-frozen 冻结段最短帧数，短于该值的不算分割点（默认 3）
  --merge-gap  间隔 ≤ 该帧数的相邻冻结段合并为一个冻结区间（默认 0）
  --min-seq    丢弃帧数小于该值的序列（默认 1，即全部保留）
  --dup-dir    冻结代表帧所在目录名（默认 image）
  --dry-run    只打印统计，不写任何文件
"""

import argparse
import os

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="按近乎完全相同的帧切分序列")
    p.add_argument("--input", "-i", help="输入帧目录（PNG/JPG/BMP）")
    p.add_argument("--video", "-v", help="或输入 MP4 路径")
    p.add_argument("--outdir", "-o", required=True, help="输出根目录")
    p.add_argument("--tol", type=float, default=0.5,
                   help="相邻帧视为相同的平均像素差阈值（0 = 逐像素完全相同）")
    p.add_argument("--min-frozen", type=int, default=3,
                   help="冻结段最短帧数，短于该值的不算分割点（默认 3）")
    p.add_argument("--merge-gap", type=int, default=0,
                   help="间隔 ≤ 该帧数的相邻冻结段合并为一个冻结区间（默认 0）")
    p.add_argument("--min-seq", type=int, default=1, help="丢弃帧数小于该值的序列（默认 1）")
    p.add_argument("--dup-dir", default="image", help="冻结代表帧的目录名（默认 image）")
    p.add_argument("--dry-run", action="store_true", help="只统计不写文件")
    return p.parse_args()


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def iter_frames(input_dir, video):
    """依次产出 (文件名, BGR 图像)。"""
    if video:
        cap = cv2.VideoCapture(video)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield f"{idx:05d}.png", frame
            idx += 1
        cap.release()
    else:
        for f in sorted(os.listdir(input_dir)):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            img = cv2.imread(os.path.join(input_dir, f))
            if img is None:
                continue
            yield f, img


def mean_abs_diff(a, b):
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main():
    args = parse_args()
    if not args.input and not args.video:
        raise SystemExit("请提供 --input 或 --video")

    # ---------- 第一遍：扫描，找出冻结段 ----------
    print("第一遍扫描：检测相邻帧差异…")
    names = []        # 文件名（与帧序号一一对应）
    runs = []         # 冻结段 [(start, end), ...]（闭区间，按帧序号）
    prev = None
    run_start = None
    n = 0
    for name, frame in iter_frames(args.input, args.video):
        names.append(name)
        if prev is not None and mean_abs_diff(frame, prev) <= args.tol:
            if run_start is None:
                run_start = n - 1          # 冻结段从上一帧开始
        else:
            if run_start is not None:
                runs.append((run_start, n - 1))
                run_start = None
        prev = frame
        n += 1

    if n == 0:
        raise SystemExit("没有读到任何帧")
    if run_start is not None:
        runs.append((run_start, n - 1))

    runs = [(s, e) for s, e in runs if (e - s + 1) >= args.min_frozen]

    # 合并相邻 / 接近的冻结段为"冻结区间"（间隔 ≤ --merge-gap 才合并）
    merged = []
    for s, e in sorted(runs):
        if merged and s <= merged[-1][1] + 1 + args.merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    runs = merged

    # ---------- 切分：冻结段之外的连续区间 ----------
    segments = []
    cur = []
    ri = 0
    for i in range(n):
        while ri < len(runs) and i > runs[ri][1]:
            ri += 1
        if ri < len(runs) and runs[ri][0] <= i <= runs[ri][1]:
            if cur:                        # 进入冻结段 → 结束当前序列
                segments.append(cur)
                cur = []
        else:
            cur.append(i)
    if cur:
        segments.append(cur)

    kept = [s for s in segments if len(s) >= args.min_seq]

    # ---------- 统计报告 ----------
    print(f"总帧数 {n}，阈值 tol={args.tol}")
    print(f"检测到 {len(runs)} 个冻结段（分割点）：")
    for k, (s, e) in enumerate(runs, 1):
        print(f"  冻结段 {k}: 帧 {names[s]} ~ {names[e]}（{e - s + 1} 帧）"
              f"  代表帧 → {args.dup_dir}/{names[s]}")
    print(f"切出 {len(segments)} 段序列，保留 {len(kept)} 段：")
    for k, seg in enumerate(kept, 1):
        print(f"  sequence_{k}: {names[seg[0]]} ~ {names[seg[-1]]}（{len(seg)} 帧）")
    kept_frames = sum(len(s) for s in kept)
    print(f"合计：{len(runs)} 帧代表 + {kept_frames} 帧序列 = {len(runs) + kept_frames} 帧"
          f"（丢弃 {n - len(runs) - kept_frames} 帧重复帧）")

    if args.dry_run:
        print("（--dry-run：未写出任何文件）")
        return

    # ---------- 第二遍：写出需要的帧 ----------
    out_root = os.path.abspath(args.outdir)
    dup_dir = os.path.join(out_root, args.dup_dir)
    os.makedirs(dup_dir, exist_ok=True)

    targets = {}                                   # 帧序号 -> 输出路径
    for s, _ in runs:
        targets[s] = os.path.join(dup_dir, names[s])
    for k, seg in enumerate(kept, 1):
        seq_dir = os.path.join(out_root, f"sequence_{k}")
        os.makedirs(seq_dir, exist_ok=True)
        for i in seg:
            targets[i] = os.path.join(seq_dir, names[i])

    print("第二遍写出：")
    for i, (_, frame) in enumerate(iter_frames(args.input, args.video)):
        path = targets.get(i)
        if path:
            cv2.imwrite(path, frame)

    print(f"完成 → {out_root}")
    print(f"  {args.dup_dir}/: {len(runs)} 帧")
    print(f"  sequence_1..{len(kept)}/: {kept_frames} 帧")


if __name__ == "__main__":
    main()
