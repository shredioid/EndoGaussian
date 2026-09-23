#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""组织场景目录：把切分好的 sequence_k 变成 EndoGaussian(endonerf 分支) 可用的场景骨架。

产出结构（<out_root>/<scene>/）：
    images/      # 帧图（保留原始文件名，字典序 = 时间序）
    masks/       # 占位全黑（mask = 1 - 像素/255 = 1 → 全图有效）；真 mask 到位后直接覆盖
    scene_meta.json

用法：
    # 预览（不写文件）
    python scripts/deepAndColmap/build_scene_dirs.py --dry-run

    # 正式生成 6 个场景（硬链接，省磁盘）
    python scripts/deepAndColmap/build_scene_dirs.py

    # 自定义：把冻结代表帧并进某一场景（保持原帧号 → 时间序正确）
    python scripts/deepAndColmap/build_scene_dirs.py --extra-image seq_4=../image_3/00565.png

    # 强制覆盖重建
    python scripts/deepAndColmap/build_scene_dirs.py --force

注意：
  * masks 只是占位，让 loader 的 assert 通过；全黑 → 全图有效 → 初始点云 = 100 万点，
    显存吃紧时建议先给一个粗略 mask（参考 环境安装配置说明.md 的“故障排查”）。
  * 三个目录 images/ masks/ monodepth/ 的文件名必须一一对应，所以统一保留原文件名。
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

from PIL import Image   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="组织 EndoGaussian endonerf 场景目录")
    p.add_argument("--src-root", default=C.DEFAULT_SRC_ROOT, help="切分后的帧目录所在根目录")
    p.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT, help="场景输出根目录")
    p.add_argument("--seqs", nargs="+", default=["sequence_{}".format(i) for i in range(1, 7)],
                   help="源序列目录名（相对 --src-root）")
    p.add_argument("--name-map", default="", help="重命名映射，如 'sequence_1=seq_1,sequence_3=cut_a'")
    p.add_argument("--extra-image", action="append", default=[],
                   help="额外并入某场景的帧，格式 <场景名>=<图片路径>，可重复")
    p.add_argument("--copy", action="store_true", help="复制文件（默认硬链接，失败自动退回复制）")
    p.add_argument("--mask-mode", choices=["placeholder-black", "none"], default="placeholder-black",
                   help="masks/ 生成方式（默认占位全黑）")
    p.add_argument("--force", action="store_true", help="已存在的场景目录先清空重建")
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不写文件")
    return p.parse_args()


def parse_name_map(s):
    m = {}
    for item in (s or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            C.die("--name-map 格式错误：{}（应为 old=new）".format(item))
        k, v = item.split("=", 1)
        m[k.strip()] = v.strip()
    return m


def place(src, dst, copy, dry=False):
    if dry:
        return
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)          # 硬链接：同盘零拷贝
    except OSError:
        shutil.copy2(src, dst)     # 跨盘/不支持硬链接时退回复制


def main():
    args = parse_args()
    name_map = parse_name_map(args.name_map)

    extra = {}
    for item in args.extra_image:
        if "=" not in item:
            C.die("--extra-image 格式错误：{}（应为 <场景名>=<图片路径>）".format(item))
        scene, path = item.split("=", 1)
        extra.setdefault(scene.strip(), []).append(os.path.abspath(path.strip()))

    summary = []
    for seq in args.seqs:
        src_dir = os.path.join(args.src_root, seq)
        if not os.path.isdir(src_dir) and not os.path.isabs(seq):
            C.die("源目录不存在：{}".format(src_dir))
        scene = name_map.get(seq) or C.default_scene_name(os.path.basename(seq.rstrip("/")))
        dst_dir = os.path.join(args.out_root, scene)

        frames = [(f, os.path.join(src_dir, f)) for f in C.list_images(src_dir)]
        for p in extra.get(scene, []):
            if not os.path.isfile(p):
                C.die("--extra-image 指定的文件不存在：{}".format(p))
            frames.append((os.path.basename(p), p))
        if not frames:
            C.warn("{} 没有图像，跳过".format(src_dir))
            continue

        # 按文件名排序（原帧号命名 → 排序后天然是正确的时间序）
        frames = sorted(frames, key=lambda fn: fn[0])
        base_names = [n for n, _ in frames]
        dup = sorted({n for n in base_names if base_names.count(n) > 1})
        if dup:
            C.die("{} 存在重名帧 {}，请先重命名（三目录文件名必须一一对应）".format(seq, dup))

        n_before = len(C.list_images(os.path.join(dst_dir, "images"))) if os.path.isdir(dst_dir) else 0
        if os.path.isdir(dst_dir):
            if not args.force and n_before:
                C.log("跳过（已存在 {} 帧）：{}（--force 可重建）".format(n_before, C.rel(dst_dir)))
                summary.append((scene, n_before, "skip"))
                continue
            if args.force and not args.dry_run:
                shutil.rmtree(dst_dir)

        if args.dry_run:
            C.log("[dry-run] 会生成 {}：{} 帧（含额外 {} 帧）".format(
                C.rel(dst_dir), len(frames), len(extra.get(scene, []))))
            for name, path in frames:
                if path in set(extra.get(scene, [])):
                    C.log("          + 额外帧 {} <- {}".format(name, C.rel(path)))
            summary.append((scene, len(frames), "dry-run"))
            continue

        img_dir = os.path.join(dst_dir, "images")
        mask_dir = os.path.join(dst_dir, "masks")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        w = h = None
        names = []
        for name, src_file in frames:
            place(src_file, os.path.join(img_dir, name), args.copy)
            names.append(name)
            if w is None:
                w, h = C.image_size(src_file)
            if args.mask_mode == "placeholder-black":
                Image.new("L", (w, h), 0).save(os.path.join(mask_dir, name))

        C.write_json(os.path.join(dst_dir, "scene_meta.json"), {
            "scene": scene,
            "source": C.rel(src_dir),
            "num_frames": len(names),
            "image_size": [w, h],
            "frames": names,
            "mask_mode": args.mask_mode,
            "extra_images": [os.path.basename(p) for p in extra.get(scene, [])],
            "note": "masks 为占位全黑（全图有效），替换真 mask 时保持文件名一致",
        })
        C.log("生成 {}：{} 帧，{}x{}".format(C.rel(dst_dir), len(names), w, h))
        summary.append((scene, len(names), "ok"))

    C.log("---- 汇总 ----")
    for scene, n, status in summary:
        C.log("  {:<16} {:>5} 帧  [{}]".format(scene, n, status))
    if args.dry_run:
        C.log("（dry-run，未写任何文件）")


if __name__ == "__main__":
    main()
