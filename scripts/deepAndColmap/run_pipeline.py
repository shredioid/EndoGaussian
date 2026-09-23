#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键串联：组织目录 → COLMAP 位姿 → 单目深度 → 尺度对齐/poses_bounds → 自检 → 配置。

每个场景的完整链路（<scene> = <out_root>/<name>）：
    1. build_scene_dirs.py                 images/ + masks 占位
    2. make_poses.py --stage colmap         COLMAP SfM + 稀疏观测
    3. make_monodepth.py                    Depth-Anything-V2 → monodepth/
    4. make_poses.py --stage finalize       尺度对齐 α + poses_bounds.npy
    5. check_scene.py                       一致性/几何自检 + 目检图
    6. make_configs.py                      arguments/endonerf/<scene>.py

用法：
    # 全部跑（先用最小的一段试通，见 README）
    python scripts/deepAndColmap/run_pipeline.py --seqs sequence_1

    # 只跑其中几步 / 只挑某些场景
    python scripts/deepAndColmap/run_pipeline.py --skip build --only seq_1 --skip-existing

    # 深度用 GPU、SfM 换 sequential 匹配
    python scripts/deepAndColmap/run_pipeline.py --seqs sequence_1 --device cuda --matcher sequential

日志：<out_root>/logs/<scene>.<step>.log
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STEPS = ["build", "colmap", "depth", "finalize", "check", "config"]


def parse_args():
    p = argparse.ArgumentParser(description="EndoGaussian 数据（位姿+深度）一键流水线")
    src = p.add_argument_group("数据来源 / 输出")
    src.add_argument("--src-root", default=C.DEFAULT_SRC_ROOT)
    src.add_argument("--out-root", default=C.DEFAULT_OUT_ROOT)
    src.add_argument("--seqs", nargs="+", default=["sequence_{}".format(i) for i in range(1, 7)])
    src.add_argument("--name-map", default="", help="重命名映射，如 'sequence_1=seq_1,...'")
    src.add_argument("--extra-image", action="append", default=[],
                     help="并入某场景的额外帧 <场景名>=<图片路径>（如 seq_4=../image_3/00565.png）")
    src.add_argument("--only", nargs="+", default=[], help="只处理这些场景名")
    src.add_argument("--skip", nargs="+", default=[], choices=STEPS, help="跳过某些步骤")
    src.add_argument("--dry-run", action="store_true")
    src.add_argument("--keep-going", action="store_true", help="某步失败后继续下一个场景")

    env = p.add_argument_group("环境")
    env.add_argument("--python", default=sys.executable, help="跑各步骤脚本的解释器（默认本进程）")
    env.add_argument("--colmap", default=None, help="colmap 可执行文件路径")
    env.add_argument("--use-gpu", default="auto", choices=["auto", "1", "0"])

    mo = p.add_argument_group("深度（make_monodepth.py）")
    mo.add_argument("--backend", default="hf", choices=["hf", "official"])
    mo.add_argument("--model", default="depth-anything/Depth-Anything-V2-Base-hf")
    mo.add_argument("--dav2-repo", default="")
    mo.add_argument("--ckpt", default="")
    mo.add_argument("--encoder", default="vitb")
    mo.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    mo.add_argument("--invert", action="store_true", help="强制反转深度方向判定")

    po = p.add_argument_group("位姿（make_poses.py）")
    po.add_argument("--camera-model", default="SIMPLE_RADIAL",
                    choices=["SIMPLE_RADIAL", "OPENCV", "SIMPLE_PINHOLE", "PINHOLE"])
    po.add_argument("--matcher", default="exhaustive",
                    choices=["exhaustive", "sequential", "vocab_tree", "spatial"])
    po.add_argument("--vocab-tree", default="")
    po.add_argument("--init-fov-deg", type=float, default=70.0)
    po.add_argument("--no-init-params", action="store_true")
    po.add_argument("--refine-focal", type=int, default=1, choices=[0, 1])
    po.add_argument("--max-features", type=int, default=8192)
    po.add_argument("--sift-affine", action="store_true")
    po.add_argument("--interp-gap", type=int, default=1)
    po.add_argument("--use-undistorted-images", action="store_true")
    po.add_argument("--keep-undistorted-images", action="store_true")
    po.add_argument("--resume", action="store_true",
                    help="复用已存在的 _colmap 工作目录（默认清空重跑）")

    p.add_argument("--overwrite", action="store_true", help="覆盖已有结果")
    p.add_argument("--skip-existing", action="store_true",
                   help="若场景已有 poses_bounds.npy 就整段跳过")
    return p.parse_args()


def scene_names(args):
    name_map = {}
    for item in (args.name_map or "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            name_map[k.strip()] = v.strip()
    return [name_map.get(s) or C.default_scene_name(os.path.basename(s.rstrip("/"))) for s in args.seqs]


def step(name, cmd, log_path, dry_run, keep_going):
    C.log("--- [{}] ---".format(name))
    try:
        C.run(cmd, log_path=log_path, dry_run=dry_run)
        return True
    except SystemExit as e:
        C.warn("步骤 {} 失败：{}".format(name, e))
        if not keep_going:
            raise
        return False


def main():
    args = parse_args()
    names = scene_names(args)
    os.makedirs(os.path.join(args.out_root, "logs"), exist_ok=True)
    skipped = set(args.skip)
    results = []

    if "build" not in skipped:
        cmd = [args.python, os.path.join(SCRIPT_DIR, "build_scene_dirs.py"),
               "--src-root", args.src_root, "--out-root", args.out_root,
               "--seqs"] + args.seqs
        if args.name_map:
            cmd += ["--name-map", args.name_map]
        for e in args.extra_image:
            cmd += ["--extra-image", e]
        if args.overwrite:
            cmd += ["--force"]
        step("build", cmd, os.path.join(args.out_root, "logs", "build.log"), args.dry_run, args.keep_going)

    for seq, name in zip(args.seqs, names):
        if args.only and name not in args.only:
            continue
        scene = os.path.join(args.out_root, name)
        logs = os.path.join(args.out_root, "logs")
        if args.skip_existing and os.path.exists(os.path.join(scene, "poses_bounds.npy")):
            C.log("跳过 {}（已有 poses_bounds.npy）".format(name))
            results.append((name, "skip"))
            continue
        if not os.path.isdir(scene):
            C.warn("场景目录不存在，跳过：{}（先跑 build 或去掉 --skip build）".format(C.rel(scene)))
            results.append((name, "missing"))
            continue

        C.log("=" * 78)
        C.log("场景 {} ← {}".format(name, seq))
        ok = True

        if "colmap" not in skipped:
            cmd = [args.python, os.path.join(SCRIPT_DIR, "make_poses.py"),
                   "--scene", scene, "--stage", "colmap",
                   "--use-gpu", args.use_gpu, "--camera-model", args.camera_model,
                   "--matcher", args.matcher, "--init-fov-deg", str(args.init_fov_deg),
                   "--refine-focal", str(args.refine_focal),
                   "--max-features", str(args.max_features),
                   "--interp-gap", str(args.interp_gap)]
            if args.colmap:
                cmd += ["--colmap", args.colmap]
            if args.vocab_tree:
                cmd += ["--vocab-tree", args.vocab_tree]
            if args.no_init_params:
                cmd += ["--no-init-params"]
            if args.sift_affine:
                cmd += ["--sift-affine"]
            if args.resume:
                cmd += ["--resume"]
            if args.use_undistorted_images:
                cmd += ["--use-undistorted-images"]
            if args.keep_undistorted_images:
                cmd += ["--keep-undistorted-images"]
            ok = step("colmap", cmd, os.path.join(logs, "{}.colmap.log".format(name)),
                      args.dry_run, args.keep_going) and ok

        if "depth" not in skipped and ok:
            cmd = [args.python, os.path.join(SCRIPT_DIR, "make_monodepth.py"), "--scene", scene,
                   "--backend", args.backend, "--model", args.model,
                   "--encoder", args.encoder, "--device", args.device]
            if args.dav2_repo:
                cmd += ["--dav2-repo", args.dav2_repo]
            if args.ckpt:
                cmd += ["--ckpt", args.ckpt]
            if args.invert:
                cmd += ["--invert"]
            if args.overwrite:
                cmd += ["--overwrite"]
            ok = step("depth", cmd, os.path.join(logs, "{}.depth.log".format(name)),
                      args.dry_run, args.keep_going) and ok

        if "finalize" not in skipped and ok:
            cmd = [args.python, os.path.join(SCRIPT_DIR, "make_poses.py"), "--scene", scene,
                   "--stage", "finalize", "--interp-gap", str(args.interp_gap)]
            ok = step("finalize", cmd, os.path.join(logs, "{}.finalize.log".format(name)),
                      args.dry_run, args.keep_going) and ok

        if "check" not in skipped and ok:
            cmd = [args.python, os.path.join(SCRIPT_DIR, "check_scene.py"), "--scene", scene]
            ok = step("check", cmd, os.path.join(logs, "{}.check.log".format(name)),
                      args.dry_run, args.keep_going) and ok

        if "config" not in skipped and ok:
            cmd = [args.python, os.path.join(SCRIPT_DIR, "make_configs.py"), "--scene", scene]
            if args.overwrite:
                cmd += ["--overwrite"]
            ok = step("config", cmd, os.path.join(logs, "{}.config.log".format(name)),
                      args.dry_run, args.keep_going) and ok

        results.append((name, "ok" if ok else "fail"))

    C.log("=" * 78)
    C.log("流水线汇总（日志目录 {}）".format(C.rel(os.path.join(args.out_root, "logs"))))
    for name, status in results:
        C.log("  {:<16} {}".format(name, status))
    C.log("下一步：python scripts/deepAndColmap/check_scene.py --scene "
          "{}".format(os.path.join(C.rel(args.out_root), results[0][0]) if results else "<scene>"))


if __name__ == "__main__":
    main()
