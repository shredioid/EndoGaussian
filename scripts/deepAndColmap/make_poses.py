#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""位姿：COLMAP SfM → poses_bounds.npy（含“单目深度 ↔ 位姿”尺度对齐）

分两个 stage（也可 --stage all 一次跑完）：

  stage colmap    跑 COLMAP（feature_extractor / matcher / mapper / image_undistorter），
                  输出 <scene>/_colmap/**，并把位姿、内参、稀疏点与 2D 观测整理成：
                      <scene>/poses_work/colmap_meta.json   位姿 + 内参 + 覆盖率
                      <scene>/poses_work/sparse_points.npy  稀疏点 (M,3)
                      <scene>/poses_work/sparse_rgb.npy
                      <scene>/poses_work/obs.npz            每个 2D 观测的 (x, y, 相机空间 z)

  stage finalize  读上面产物 + monodepth/，求尺度系数 α 并写出最终：
                      <scene>/poses_bounds.npy   (N,17) float64，LLFF 约定
                      <scene>/poses_meta.json    合并后的元数据（α、覆盖率、校验值）
                      <scene>/sparse_points.ply  目检用（已按 α 缩放）

约定（必须与 scene/endo_loader.py 一致）：
  * poses_bounds = [R_c2w(9) | α·t_c2w(3) | h, w, f(3) | near, far(2)]，共 17 列；
    **不**做 LLFF 的 y/z 翻转 —— loader 里那句翻转是注释掉的，官方 EndoNeRF 数据
    的 R0 = I 也印证了“存原始 COLMAP 的 cam2world”。
  * f 取 undistort 后 PINHOLE 的 (fx+fy)/2；主点强制假定为图像中心（loader 硬编码）。
  * 尺度对齐：loader 单目深度为 d = 0.4/(v/255)，与 COLMAP 稀疏点的相机空间 z 做中位数
    比值得到 α，再把位姿平移 t 乘 α —— 这样 get_init_pts() 用深度反投影出的初始点云，
    与相机位姿处在同一尺度（否则初始化整体错位）。

用法：
    # 1) SfM
    python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_1 --stage colmap
    # 2) （跑 make_monodepth.py 生成深度）
    # 3) 对齐 + 写 poses_bounds.npy
    python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_1 --stage finalize
    # 或一次跑完（深度已有的话）
    python scripts/deepAndColmap/make_poses.py --scene data/endonerf/seq_7 --stage all
"""

import argparse
import datetime
import glob
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

from PIL import Image   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="COLMAP 位姿 → poses_bounds.npy")
    p.add_argument("--scene", nargs="+", required=True, help="场景目录（含 images/）")
    p.add_argument("--stage", choices=["colmap", "finalize", "all"], default="all")
    p.add_argument("--colmap", default=None, help="colmap 可执行文件路径")

    # --- SfM 参数
    p.add_argument("--use-gpu", default="auto", choices=["auto", "1", "0"], help="SIFT 是否用 GPU")
    p.add_argument("--camera-model", default="SIMPLE_RADIAL",
                   choices=["SIMPLE_RADIAL", "OPENCV", "SIMPLE_PINHOLE", "PINHOLE"])
    p.add_argument("--init-fov-deg", type=float, default=70.0,
                   help="内参初值用的视场角（配合 --no-init-params 关闭）")
    p.add_argument("--no-init-params", action="store_true",
                   help="不给内参初值，完全让 COLMAP 估计（弱纹理时容易跑飞）")
    p.add_argument("--refine-focal", type=int, default=1, choices=[0, 1],
                   help="BA 中是否优化焦距（默认 1；想要完全固定就用 0）")
    p.add_argument("--refine-extra-params", type=int, default=0, choices=[0, 1],
                   help="BA 中是否优化畸变（默认 0，内镜非刚性场景建议关掉）")
    p.add_argument("--matcher", default="exhaustive",
                   choices=["exhaustive", "sequential", "vocab_tree", "spatial"])
    p.add_argument("--vocab-tree", default="", help="--matcher vocab_tree 时需要的 vocab tree 文件")
    p.add_argument("--max-features", type=int, default=8192)
    p.add_argument("--sift-affine", action="store_true", help="开启 SIFT 仿射不变（更强但更慢）")
    p.add_argument("--mapper-min-num-matches", type=int, default=15)
    p.add_argument("--mapper-filter-max-reproj", type=float, default=4.0)
    p.add_argument("--mapper-init-min-tri-angle", type=float, default=4.0)
    p.add_argument("--mapper-ba-global-tol", type=float, default=1e-6)
    p.add_argument("--keep-undistorted-images", action="store_true",
                   help="保留 undistort 后的图像（默认删掉省磁盘；训练用原始图）")
    p.add_argument("--use-undistorted-images", action="store_true",
                   help="⚠️ 用 undistort 后的图像替换 images/（原图移到 images_original/，"
                        "并清空 monodepth/ 需重新生成）")

    # --- finalize 参数
    p.add_argument("--interp-gap", type=int, default=1,
                   help="未注册帧的插值上限：两侧已注册帧间隔 ≤ 该值就线性插值位姿（默认 1）")
    p.add_argument("--no-drop-unregistered", action="store_true",
                   help="未注册且无法插值的帧：默认移到 <scene>/unregistered/；加了本参数则直接报错")
    p.add_argument("--mono-const", type=float, default=C.MONO_DEPTH_CONST,
                   help="loader 里单目深度的常数（默认 0.4，仅在改了 loader 时才需要动）")
    p.add_argument("--depth-subdir", default="monodepth")

    p.add_argument("--overwrite", action="store_true", help="覆盖已有结果（colmap stage 默认就会干净重跑）")
    p.add_argument("--resume", action="store_true",
                   help="复用已有 _colmap 工作目录（默认清空重跑，避免残留 database 导致 feature_extractor 报错）")
    p.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    return p.parse_args()


# ================================================================== stage: colmap
def colmap_stage(scene, args):
    images_dir = os.path.join(scene, "images")
    frames = C.list_images(images_dir)
    if not frames:
        C.die("{} 下没有图像".format(images_dir))
    w, h = C.image_size(os.path.join(images_dir, frames[0]))

    ws = os.path.join(scene, "_colmap")
    db = os.path.join(ws, "database.db")
    log_path = os.path.join(ws, "colmap.log")
    if os.path.isdir(ws) and not args.resume and not args.dry_run:
        # 默认干净重跑：上一次失败残留的 database.db 会让 feature_extractor 直接报错
        shutil.rmtree(ws)
        C.log("清空工作目录 {}（干净重跑；--resume 可复用已有 database/sparse）".format(C.rel(ws)))
    os.makedirs(ws, exist_ok=True)

    use_gpu_want = (C.has_gpu() if args.use_gpu == "auto" else args.use_gpu == "1")
    build_cuda = C.colmap_has_cuda(args.colmap_path)
    use_gpu = bool(use_gpu_want and build_cuda)
    if use_gpu_want and not build_cuda:
        C.warn("当前 colmap 二进制不带 GPU 支持（without GPU support）→ SIFT 走 CPU")
    elif args.use_gpu == "1" and not C.has_gpu():
        C.warn("要求用 GPU 但 nvidia-smi 看不到设备 → 自动退回 CPU")

    # 选项名随 COLMAP 版本变化，先探测（注意子命令名必须带 _matcher 后缀）
    MATCHER_CMD = {"exhaustive": "exhaustive_matcher", "sequential": "sequential_matcher",
                   "spatial": "spatial_matcher", "vocab_tree": "vocab_tree_matcher"}
    gpu_opt_ext = C.colmap_option(args.colmap_path, "feature_extractor",
                                  ["SiftExtraction.use_gpu", "FeatureExtraction.use_gpu"])
    gpu_opt_match = C.colmap_option(args.colmap_path, MATCHER_CMD[args.matcher],
                                    ["SiftMatching.use_gpu", "FeatureMatching.use_gpu"])
    C.log("场景 {}：{} 帧，{}x{}，SIFT 使用 GPU = {}（colmap {}{}）".format(
        os.path.basename(scene.rstrip("/")), len(frames), w, h, use_gpu,
        "带" if build_cuda else "不带", " GPU 支持"))

    # 1) 特征提取（--resume 且已有 database 时跳过）
    resume_db = bool(args.resume and os.path.exists(db))
    if resume_db:
        C.log("--resume：复用已有 database.db，跳过特征提取与匹配")
    else:
        cmd = [args.colmap_path, "feature_extractor",
               "--database_path", db,
               "--image_path", images_dir,
               "--ImageReader.single_camera", "1",
               "--ImageReader.camera_model", args.camera_model,
               "--SiftExtraction.max_num_features", args.max_features]
        if gpu_opt_ext:
            cmd += ["--" + gpu_opt_ext, "1" if use_gpu else "0"]
        else:
            C.warn("无法探测到 GPU 开关选项；若特征提取因 use_gpu 默认值失败，请用 --use-gpu 0 或换 COLMAP 版本")
        if args.sift_affine:
            cmd += ["--SiftExtraction.estimate_affine_shape", "1",
                    "--SiftExtraction.domain_size_pooling", "1"]
        if not args.no_init_params:
            params, f_init = C.camera_params_from_fov(args.camera_model, w, h, args.init_fov_deg)
            cmd += ["--ImageReader.camera_params", params]
            C.log("内参初值：{} = {}（FOV {}°，f≈{:.1f}px）".format(args.camera_model, params, args.init_fov_deg, f_init))
        C.run(cmd, log_path=log_path, dry_run=args.dry_run)

    # 2) 匹配（--resume 时跳过）
    if resume_db:
        match_cmd = None
    elif args.matcher == "vocab_tree":
        if not args.vocab_tree or not os.path.isfile(args.vocab_tree):
            C.die("--matcher vocab_tree 需要 --vocab-tree 指向有效的 vocab tree 文件")
        match_cmd = [args.colmap_path, "vocab_tree_matcher",
                     "--database_path", db, "--VocabTreeMatching.vocab_tree_path", args.vocab_tree]
    elif args.matcher == "sequential":
        match_cmd = [args.colmap_path, "sequential_matcher",
                     "--database_path", db,
                     "--SequentialMatching.overlap", "10",
                     "--SequentialMatching.quadratic_overlap", "1"]
    elif args.matcher == "spatial":
        match_cmd = [args.colmap_path, "spatial_matcher", "--database_path", db]
    else:
        match_cmd = [args.colmap_path, "exhaustive_matcher", "--database_path", db]
    if match_cmd is not None:
        if gpu_opt_match:
            match_cmd += ["--" + gpu_opt_match, "1" if use_gpu else "0"]
        else:
            C.warn("无法探测到匹配器的 GPU 开关选项（{}）；若匹配阶段报 opengl_utils.cc:56 "
                   "Check failed: context_.create()，请手工把匹配器换成 CPU 版本或安装带 GPU 支持的 COLMAP"
                   .format(MATCHER_CMD[args.matcher]))
        C.run(match_cmd, log_path=log_path, dry_run=args.dry_run)

    # 3) 稀疏重建（COLMAP 4.x 要求 output_path 必须是已存在的目录）
    sparse_root = os.path.join(ws, "sparse")
    if not args.dry_run:
        os.makedirs(sparse_root, exist_ok=True)
    best, n_reg = C.find_model_dir(sparse_root) if resume_db else (None, -1)
    if best is not None and n_reg > 0:
        C.log("--resume：复用已有稀疏模型（{} 帧）{}".format(n_reg, C.rel(best)))
    else:
        mapper_cmd = [args.colmap_path, "mapper",
                      "--database_path", db,
                      "--image_path", images_dir,
                      "--output_path", sparse_root,
                      "--Mapper.ba_global_function_tolerance", args.mapper_ba_global_tol,
                      "--Mapper.ba_refine_principal_point", "0",
                      "--Mapper.ba_refine_focal_length", str(args.refine_focal),
                      "--Mapper.ba_refine_extra_params", str(args.refine_extra_params),
                      "--Mapper.filter_max_reproj_error", args.mapper_filter_max_reproj,
                      "--Mapper.init_min_tri_angle", args.mapper_init_min_tri_angle,
                      "--Mapper.min_num_matches", args.mapper_min_num_matches]
        C.run(mapper_cmd, log_path=log_path, dry_run=args.dry_run)
        if args.dry_run:
            return

        best, n_reg = C.find_model_dir(sparse_root)
        if best is None or n_reg <= 0:
            C.die("COLMAP mapper 没有产出任何模型。建议依次尝试：\n"
                  "  1) --matcher sequential（内镜视频帧间位移小，通常更稳）\n"
                  "  2) --init-fov-deg 调整先验（如 60/80），或 --no-init-params 放开估计\n"
                  "  3) --sift-affine 提升弱纹理匹配；--max-features 16384\n"
                  "  4) 该段帧太少（<40）时考虑与相邻段合并成一个场景\n"
                  "详细日志：{}".format(C.rel(log_path)))
    C.log("稀疏重建：{} 帧注册（共 {}），模型目录 {}".format(n_reg, len(frames), C.rel(best)))

    # 4) undistort（只为拿到 PINHOLE 内参；训练仍用原始图）
    undist_root = os.path.join(ws, "undistorted")
    if os.path.isdir(undist_root):
        shutil.rmtree(undist_root, ignore_errors=True)   # 重跑时避免 output_path 已存在
    os.makedirs(undist_root, exist_ok=True)
    undist_cmd = [args.colmap_path, "image_undistorter",
                  "--image_path", images_dir,
                  "--input_path", best,
                  "--output_path", undist_root,
                  "--output_type", "COLMAP"]
    C.run(undist_cmd, log_path=log_path)

    model_dir, n_reg2 = C.find_model_dir(os.path.join(undist_root, "sparse"))
    if model_dir is None:
        model_dir = best
        C.warn("找不到 undistort 后的模型，退回原始模型（内参带畸变）")

    if args.use_undistorted_images:
        und_img_dir = os.path.join(undist_root, "images")
        und_frames = C.list_images(und_img_dir)
        if not und_frames:
            C.die("--use-undistorted-images 但 {} 没有图像（undistorter 只处理已注册帧）"
                  .format(C.rel(und_img_dir)))
        backup = os.path.join(scene, "images_original")
        os.makedirs(backup, exist_ok=True)
        for f in frames:
            src = os.path.join(images_dir, f)
            if os.path.exists(src) and not os.path.exists(os.path.join(backup, f)):
                shutil.move(src, os.path.join(backup, f))
        for f in und_frames:
            shutil.copy2(os.path.join(und_img_dir, f), os.path.join(images_dir, f))
        stale = [f for f in frames if f not in set(und_frames)]
        for f in stale:
            for sub in ["masks", args.depth_subdir]:
                p = os.path.join(scene, sub, f)
                if os.path.exists(p):
                    os.makedirs(os.path.join(scene, "unregistered", sub), exist_ok=True)
                    shutil.move(p, os.path.join(scene, "unregistered", sub, f))
        dep_dir = os.path.join(scene, args.depth_subdir)
        if C.list_images(dep_dir):
            shutil.rmtree(dep_dir)
            os.makedirs(dep_dir, exist_ok=True)
            C.warn("已清空 {}（换成 undistort 图像后深度必须重算）".format(C.rel(dep_dir)))
        C.warn("已用 undistort 图像替换 images/（原图备份在 {}）；保留 {} 帧，未注册 {} 帧已挪走"
               .format(C.rel(backup), len(und_frames), len(stale)))
    if not args.keep_undistorted_images:
        for d in glob.glob(os.path.join(undist_root, "images*")):
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        if os.path.isdir(undist_root):
            C.log("已删除 undistort 图像（训练用原始图；--keep-undistorted-images 可保留）")

    # 5) 整理位姿 / 稀疏点 / 观测
    model = C.load_colmap_model(model_dir)
    cams = model["cameras"]
    if len(cams) != 1:
        C.warn("模型里有 {} 个相机（预期 single_camera=1）；取第一个".format(len(cams)))
    cam = cams[sorted(cams.keys())[0]]
    intr = C.intrinsics_from_camera(cam)

    poses = {}
    for name, im in model["images"].items():
        poses[name] = {"qvec": [float(v) for v in im["qvec"]],
                       "tvec": [float(v) for v in im["tvec"]],
                       "R_c2w": [float(v) for v in im["R_c2w"].reshape(-1)],
                       "t_c2w": [float(v) for v in im["t_c2w"].reshape(-1)]}
    registered = sorted(poses.keys())
    unregistered = [f for f in frames if f not in set(registered)]

    xyz = model["points3D"]
    rgb = model["points3D_rgb"]
    ids = model["points3D_ids"]
    work = os.path.join(scene, "poses_work")
    os.makedirs(work, exist_ok=True)
    if xyz is not None and ids is not None and ids.size:
        np.save(os.path.join(work, "sparse_points.npy"), np.asarray(xyz, dtype=np.float64))
        np.save(os.path.join(work, "sparse_rgb.npy"), np.asarray(rgb).astype(np.uint8))
        order = np.argsort(ids)
        sorted_ids = ids[order]
        obs_names, obs_x, obs_y, obs_z = [], [], [], []
        for name, im in model["images"].items():
            pids, xys = im["pids"], im["xys"]
            keep = pids > 0
            if not keep.any():
                continue
            want = pids[keep]
            pos = np.clip(np.searchsorted(sorted_ids, want), 0, sorted_ids.size - 1)
            found = sorted_ids[pos] == want                    # id → 行号（id 可能有空洞）
            if not found.any():
                continue
            X = np.asarray(xyz, dtype=np.float64)[order[pos[found]]]
            xy = xys[keep][found]
            zc = (im["R_w2c"].dot(X.T).T + im["t_w2c"])[:, 2]
            ok = (zc > 1e-6) & (xy[:, 0] >= 0) & (xy[:, 0] < cam["width"]) \
                 & (xy[:, 1] >= 0) & (xy[:, 1] < cam["height"])
            if not ok.any():
                continue
            obs_names += [name] * int(ok.sum())
            obs_x.append(xy[ok, 0]); obs_y.append(xy[ok, 1]); obs_z.append(zc[ok])
        if obs_names:
            np.savez_compressed(os.path.join(work, "obs.npz"),
                                names=np.array(obs_names), x=np.concatenate(obs_x),
                                y=np.concatenate(obs_y), z=np.concatenate(obs_z))
            C.log("2D 观测：{} 条（用于深度方向判定与尺度对齐）".format(len(obs_names)))

    meta = {
        "scene": os.path.basename(scene.rstrip("/")),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "colmap_exe": args.colmap_path,
        "use_gpu": bool(use_gpu),
        "matcher": args.matcher,
        "model_dir": C.rel(model_dir),
        "camera_model_colmap": cam["model"],
        "camera_params_colmap": cam["params"],
        "intrinsics": {"model": intr["model"], "width": cam["width"], "height": cam["height"],
                       "fx": intr["fx"], "fy": intr["fy"], "cx": intr["cx"], "cy": intr["cy"],
                       "dist": intr["dist"]},
        "num_images": len(frames),
        "num_registered": len(registered),
        "registered": registered,
        "unregistered": unregistered,
        "num_points3D": 0 if xyz is None else int(xyz.shape[0]),
        "poses": poses,
    }
    C.write_json(os.path.join(work, "colmap_meta.json"), meta)
    C.log("覆盖率 {}/{} = {:.1f}%；内参 f=({:.2f},{:.2f}) c=({:.2f},{:.2f}) 畸变={}".format(
        len(registered), len(frames), 100.0 * len(registered) / len(frames),
        intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["dist"]))
    if abs(intr["cx"] - cam["width"] / 2.0) > 0.05 * cam["width"] or \
       abs(intr["cy"] - cam["height"] / 2.0) > 0.05 * cam["height"]:
        C.warn("主点偏离图像中心 >5%：({:.1f},{:.1f}) vs ({:.1f},{:.1f})；"
               "loader 假定主点在中心，偏差大时几何会有偏"
               .format(intr["cx"], intr["cy"], cam["width"] / 2.0, cam["height"] / 2.0))


# =============================================================== stage: finalize
def read_mono_depth(path, mono_const):
    """复刻 loader 的单目深度读取：v = arr[...,0]/255 → depth = mono_const / v。"""
    v = np.asarray(Image.open(path))[..., 0].astype(np.float32) / 255.0
    depth = np.full(v.shape, np.nan, dtype=np.float32)
    m = v > 0
    depth[m] = mono_const / v[m]
    if (~m).any():
        depth[~m] = np.nanmax(depth[m])       # loader 里把 0 视作最远
    return depth


def finalize_stage(scene, args):
    work = os.path.join(scene, "poses_work")
    meta_path = os.path.join(work, "colmap_meta.json")
    if not os.path.exists(meta_path):
        C.die("缺少 {}，请先跑 --stage colmap".format(C.rel(meta_path)))
    meta = C.read_json(meta_path)

    images_dir = os.path.join(scene, "images")
    frames = C.list_images(images_dir)
    depth_dir = os.path.join(scene, args.depth_subdir)
    depth_files = {f: os.path.join(depth_dir, f) for f in C.list_images(depth_dir)}
    if not depth_files:
        C.die("{} 下没有深度图，请先跑 make_monodepth.py".format(C.rel(depth_dir)))

    poses_raw = {k: (np.array(v["R_c2w"], dtype=np.float64).reshape(3, 3),
                     np.array(v["t_c2w"], dtype=np.float64).reshape(3))
                 for k, v in meta["poses"].items()}

    # ---------- 1) 补齐/剔除未注册帧 ----------
    missing = [f for f in frames if f not in poses_raw]
    interp, dropped = [], []
    for f in missing:
        i = frames.index(f)
        left = next((j for j in range(i - 1, -1, -1) if frames[j] in poses_raw), None)
        right = next((j for j in range(i + 1, len(frames)) if frames[j] in poses_raw), None)
        if left is None or right is None or (i - left) > args.interp_gap or (right - i) > args.interp_gap:
            dropped.append(f)
            continue
        t = (i - left) / float(right - left)
        poses_raw[f] = C.interp_c2w(poses_raw[frames[left]], poses_raw[frames[right]], t)
        interp.append(f)
    if interp:
        C.log("插值补齐 {} 帧：{}".format(len(interp), interp[:8]))
    if dropped:
        if args.no_drop_unregistered:
            C.die("有 {} 帧未注册且无法插值：{}（去掉 --no-drop-unregistered 可自动移到 unregistered/）"
                  .format(len(dropped), dropped[:8]))
        for f in dropped:
            dst = os.path.join(scene, "unregistered", f)
            os.makedirs(dst, exist_ok=True)
            shutil.move(os.path.join(images_dir, f), os.path.join(dst, f))
            for sub in ["masks", args.depth_subdir]:
                src = os.path.join(scene, sub, f)
                if os.path.exists(src):
                    os.makedirs(os.path.join(dst, sub), exist_ok=True)
                    shutil.move(src, os.path.join(dst, sub, f))
        C.warn("{} 帧未注册且无法插值，已移到 {}（loader 要求三目录帧数一致）"
               .format(len(dropped), C.rel(os.path.join(scene, "unregistered"))))
        frames = [f for f in frames if f not in set(dropped)]
    if not frames:
        C.die("{} 没有任何可用帧（全部未注册），请回退检查 SfM 参数".format(scene))

    # ---------- 2) 尺度对齐：α = median(d_loader / z_sparse) ----------
    alpha, align_info = 1.0, {"num_points": 0}
    obs_path = os.path.join(work, "obs.npz")
    if os.path.exists(obs_path) and frames:
        obs = np.load(obs_path, allow_pickle=True)
        names, xs, ys, zs = obs["names"], obs["x"], obs["y"], obs["z"]
        keep_names = set(frames)
        sel_all = np.array([n in keep_names for n in names])
        names, xs, ys, zs = names[sel_all], xs[sel_all], ys[sel_all], zs[sel_all]
        if names.size > 0:
            if names.size > 300000:      # 抽样，避免读太多 PNG
                idx = np.random.RandomState(0).choice(names.size, 300000, replace=False)
                names, xs, ys, zs = names[idx], xs[idx], ys[idx], zs[idx]
            depth_cache, ratios, depths_pred, depths_sparse = {}, [], [], []
            for n in np.unique(names):
                sel = np.where(names == n)[0]
                if n not in depth_files:
                    continue
                d = read_mono_depth(depth_files[n], args.mono_const)
                h, w = d.shape
                x = np.round(xs[sel]).astype(int); y = np.round(ys[sel]).astype(int)
                m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                if not m.any():
                    continue
                dp, dz = d[y[m], x[m]], zs[sel][m]
                ok = np.isfinite(dp) & np.isfinite(dz) & (dz > 0) & (dp > 0)
                ratios.append(dp[ok] / dz[ok])
                depths_pred.append(dp[ok]); depths_sparse.append(dz[ok])
            if ratios:
                r = np.concatenate(ratios)
                z = np.concatenate(depths_sparse); dp = np.concatenate(depths_pred)
                core = (r > np.percentile(r, 10)) & (r < np.percentile(r, 90))
                alpha = float(np.median(r[core])) if core.any() else float(np.median(r))
                log_dev = np.log(r[core] / alpha) if core.any() else np.log(r / alpha)
                corr = float(np.corrcoef(np.log(dp), np.log(z))[0, 1]) if dp.size > 10 else 0.0
                align_info = {"num_points": int(dp.size), "mono_const": args.mono_const,
                              "alpha": alpha,
                              "ratio_median": float(np.median(r)),
                              "log_ratio_mad": float(np.median(np.abs(log_dev))),
                              "frac_within_20pct": float(np.mean(np.abs(np.log(r / alpha)) < np.log(1.2))),
                              "corr_log_depth": corr}
                C.log("尺度对齐：α = {:.6g}（{} 个观测，log 偏差中位数 {:.3f}，±20% 内 {:.1f}%）"
                      .format(alpha, dp.size, align_info["log_ratio_mad"],
                              100 * align_info["frac_within_20pct"]))
                if corr < 0.2:
                    C.die("单目深度与稀疏点深度的相关性异常（corr={:.3f}）。\n"
                          "可能原因：深度方向反了（重跑 make_monodepth.py 加 --invert）、"
                          "或位姿的相机约定不对。请先看 {} 与深度图后再继续。"
                          .format(corr, C.rel(obs_path)))
            else:
                C.warn("可用观测为空，跳过尺度对齐（α 保持 1.0）")
    else:
        C.warn("没有 obs.npz，跳过尺度对齐（α 保持 1.0）—— 有 GPU 才能跑 SfM 时请务必补上")

    # ---------- 3) 写 poses_bounds.npy ----------
    intr = meta["intrinsics"]
    f = float(intr["fx"] + intr["fy"]) / 2.0
    w, h = C.image_size(os.path.join(images_dir, frames[0]))
    if [intr["width"], intr["height"]] != [w, h]:
        C.warn("内参记录的分辨率 {}x{} 与图像 {}x{} 不一致：f 需按图像分辨率解释"
               .format(intr["width"], intr["height"], w, h))

    rows = []
    for name in frames:
        R, t = poses_raw[name]
        m = np.zeros((3, 5), dtype=np.float64)
        m[:, :4] = np.concatenate([R, (alpha * t)[:, None]], axis=1)
        m[:, 4] = [h, w, f]
        rows.append(np.concatenate([m.reshape(-1), [0.0, 0.0]]))
    pb = np.asarray(rows, dtype=np.float64)
    # bounds 两列：endonerf 分支不会用到，写成稀疏点深度的 1%~99% 分位，仅作记录
    try:
        sp = np.load(os.path.join(work, "sparse_points.npy"))
        if sp.size:
            zs = np.linalg.norm(sp - sp.mean(axis=0), axis=1) * alpha
            pb[:, -2:] = np.percentile(zs, [1, 99]).reshape(1, 2)
    except Exception:
        pass
    if not args.dry_run:
        np.save(os.path.join(scene, "poses_bounds.npy"), pb)
        C.log("写入 {}：{} 帧，hwf=({}, {}, {:.2f})，focal 尺度 α={:.6g}"
              .format(C.rel(os.path.join(scene, "poses_bounds.npy")), pb.shape[0], h, w, f, alpha))

        # 目检用点云（已按 α 缩放，与位姿同尺度）
        try:
            sp = np.load(os.path.join(work, "sparse_points.npy")) * alpha
            sp_rgb = np.load(os.path.join(work, "sparse_rgb.npy"))
            C.write_ply(os.path.join(scene, "sparse_points.ply"), sp, sp_rgb)
        except Exception as e:
            C.warn("写 sparse_points.ply 失败：{}".format(e))

        meta.update({
            "scale_alpha": alpha,
            "align": align_info,
            "final": {"num_frames": len(frames), "hwf": [h, w, f],
                      "frames": frames,
                      "interpolated": interp, "dropped_unregistered": dropped,
                      "poses_bounds": C.rel(os.path.join(scene, "poses_bounds.npy"))},
        })
        C.write_json(os.path.join(scene, "poses_meta.json"), meta)


def main():
    args = parse_args()
    args.colmap_path = C.find_colmap(args.colmap) if args.stage in ("colmap", "all") else ""
    for scene in args.scene:
        if not os.path.isdir(scene):
            C.die("场景目录不存在：{}".format(scene))
        if args.stage in ("colmap", "all"):
            colmap_stage(scene, args)
        if args.stage in ("finalize", "all"):
            finalize_stage(scene, args)


if __name__ == "__main__":
    main()
