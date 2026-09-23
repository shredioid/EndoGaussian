#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""场景自检：把 images / masks / monodepth / poses_bounds.npy 全量过一遍。

检查项：
  1. 目录一致性：images / masks / monodepth 文件名集合相同，帧数 == poses_bounds 行数
  2. 位姿格式：形状 (N,17)、R 正交（det≈1）、hwf 与图像分辨率一致
  3. 位姿质量：相机中心跳变、轨迹总长、（若有 poses_meta.json）覆盖率与插值帧数
  4. 深度图格式：**必须是 RGB 三通道**（loader 用 [...,0] 取值）、v ∈ [1,255] 且不出现 0
  5. 几何一致性：稀疏点投影处的 loader 深度 vs 相机空间 z → 中位比值应≈1、相关性应>0.2
     （这条同时验证了“相机约定没写反”和“尺度对齐 α 正确”）
  6. 输出 validate.json + 目检图 validate_plot.png

用法：
    python scripts/deepAndColmap/check_scene.py --scene data/endonerf/seq_1
    python scripts/deepAndColmap/check_scene.py --scene data/endonerf/seq_1 --no-plot
"""

import argparse
import datetime
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

from PIL import Image   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="场景一致性 / 几何自检")
    p.add_argument("--scene", nargs="+", required=True)
    p.add_argument("--depth-subdir", default="monodepth")
    p.add_argument("--mono-const", type=float, default=C.MONO_DEPTH_CONST)
    p.add_argument("--max-frames", type=int, default=0, help="只检查前 N 帧（调试用）")
    p.add_argument("--no-plot", action="store_true", help="不画目检图")
    p.add_argument("--plot-points", type=int, default=30000, help="目检图里稀疏点抽样数")
    return p.parse_args()


class Report(object):
    def __init__(self, scene):
        self.scene = scene
        self.checks = []
        self.stats = {}

    def add(self, name, level, detail=""):
        self.checks.append({"name": name, "level": level, "detail": str(detail)})
        icon = {"ok": "  OK  ", "warn": " WARN ", "fail": " FAIL "}[level]
        C.log("{} {}  {}".format(icon, name, detail))

    def ok(self, name, detail=""):
        self.add(name, "ok", detail)

    def warn(self, name, detail=""):
        self.add(name, "warn", detail)

    def fail(self, name, detail=""):
        self.add(name, "fail", detail)

    @property
    def result(self):
        if any(c["level"] == "fail" for c in self.checks):
            return "FAIL"
        if any(c["level"] == "warn" for c in self.checks):
            return "WARN"
        return "PASS"


def check_scene(scene, args):
    C.log("=" * 78)
    C.log("自检场景：{}".format(scene))
    rep = Report(os.path.basename(scene.rstrip("/")))

    img_dir = os.path.join(scene, "images")
    mask_dir = os.path.join(scene, "masks")
    dep_dir = os.path.join(scene, args.depth_subdir)
    pb_path = os.path.join(scene, "poses_bounds.npy")

    imgs = C.list_images(img_dir)
    masks = C.list_images(mask_dir)
    deps = C.list_images(dep_dir)
    if args.max_frames:
        imgs, masks, deps = imgs[:args.max_frames], masks[:args.max_frames], deps[:args.max_frames]

    # ---------- 1. 目录一致性 ----------
    for name, lst in [("images", imgs), ("masks", masks), (args.depth_subdir, deps)]:
        if not lst:
            rep.fail("目录 {} 为空".format(name))
    if not (len(imgs) == len(masks) == len(deps)):
        rep.fail("帧数不一致：images={} masks={} {}={}".format(len(imgs), len(masks), args.depth_subdir, len(deps)))
    elif set(imgs) != set(masks) or set(imgs) != set(deps):
        rep.fail("文件名集合不一致（loader 按字典序各自读取，必须一一对应）")
    else:
        rep.ok("目录一致性", "{} 帧，三目录文件名一致".format(len(imgs)))

    # ---------- 2. 位姿格式 ----------
    if not os.path.exists(pb_path):
        rep.fail("缺少 poses_bounds.npy")
        return rep
    pb = np.load(pb_path)
    if pb.ndim != 2 or pb.shape[1] != 17:
        rep.fail("poses_bounds 形状异常：{}（应为 (N,17)）".format(pb.shape))
        return rep
    if pb.shape[0] != len(imgs):
        rep.fail("poses_bounds 行数 {} != 帧数 {}".format(pb.shape[0], len(imgs)))
    poses = pb[:, :-2].reshape(-1, 3, 5)
    R = poses[:, :, :3]
    T = poses[:, :, 3]
    hwf = poses[:, :, 4]
    rep.stats["num_frames"] = int(pb.shape[0])
    rep.stats["hwf"] = [float(v) for v in hwf[0]]

    if not np.allclose(hwf, hwf[0], rtol=1e-6):
        rep.warn("各帧 hwf 不一致（loader 只用第 0 帧的 f，需所有帧共用同一内参）")

    w_img, h_img = C.image_size(os.path.join(img_dir, imgs[0]))
    if [int(hwf[0][0]), int(hwf[0][1])] != [h_img, w_img]:
        rep.fail("poses 里的 h,w=({},{}) 与图像 {}x{} 不一致".format(
            int(hwf[0][0]), int(hwf[0][1]), w_img, h_img))
    elif hwf[0][2] <= 0:
        rep.fail("焦距非正：{}".format(hwf[0][2]))
    else:
        rep.ok("位姿头 hwf", "h={} w={} f={:.2f}（图像 {}x{}）".format(
            int(hwf[0][0]), int(hwf[0][1]), hwf[0][2], w_img, h_img))

    dets = np.linalg.det(R)
    orth = np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3)).max()
    if abs(dets.mean() - 1) > 1e-3 or orth > 1e-4:
        rep.fail("旋转矩阵不正交：det 均值 {:.6f}，|RRᵀ-I|max {:.2e}".format(dets.mean(), orth))
    else:
        rep.ok("旋转矩阵正交", "det={:.6f}".format(dets.mean()))

    sizes = set()
    for f in imgs[:5]:
        sizes.add(C.image_size(os.path.join(img_dir, f)))
    if len(sizes) > 1:
        rep.fail("图像尺寸不一致：{}".format(sizes))

    # ---------- 3. 位姿质量 ----------
    centers = T                                 # cam2world 的平移即相机中心
    d = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    rep.stats["center_span"] = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
    rep.stats["path_length"] = float(d.sum())
    rep.stats["step_median"] = float(np.median(d)) if d.size else 0.0
    rep.stats["step_max"] = float(d.max()) if d.size else 0.0
    if d.size and np.median(d) > 0 and d.max() > 8 * np.median(d):
        rep.warn("相机轨迹存在跳变：step_max/step_median = {:.1f}".format(d.max() / np.median(d)))
    else:
        rep.ok("相机轨迹连续", "step 中位 {:.4g}，最大 {:.4g}，总长 {:.4g}".format(
            rep.stats["step_median"], rep.stats["step_max"], rep.stats["path_length"]))

    meta_path = os.path.join(scene, "poses_meta.json")
    if os.path.exists(meta_path):
        meta = C.read_json(meta_path)
        fin = meta.get("final", {})
        if fin.get("frames") and fin["frames"] != imgs:
            rep.fail("poses_meta.final.frames 与 images/ 实际文件名/顺序不一致（位姿会错位）")
        elif fin.get("frames"):
            rep.ok("位姿与帧序对齐", "{} 帧，顺序一致".format(len(fin["frames"])))
        cov = meta.get("num_registered", 0) / max(1, meta.get("num_images", 1))
        lvl = "ok" if cov >= 0.9 else ("warn" if cov >= 0.6 else "fail")
        rep.add("SfM 覆盖率", lvl, "{}/{} = {:.1f}%（插值 {}，剔除 {}）".format(
            meta.get("num_registered", 0), meta.get("num_images", 0), 100 * cov,
            len(fin.get("interpolated", [])), len(fin.get("dropped_unregistered", []))))
        align = meta.get("align", {})
        if align.get("num_points"):
            rep.stats["align"] = align
            lvl = "ok" if align.get("frac_within_20pct", 0) >= 0.5 else "warn"
            rep.add("尺度对齐质量", lvl, "α={:.6g}，±20% 内 {:.1f}%，相关性 {:.3f}".format(
                meta.get("scale_alpha", 1.0), 100 * align.get("frac_within_20pct", 0),
                align.get("corr_log_depth", 0.0)))
        intr = meta.get("intrinsics", {})
        if intr:
            dx = abs(intr["cx"] - intr["width"] / 2.0) / intr["width"]
            dy = abs(intr["cy"] - intr["height"] / 2.0) / intr["height"]
            lvl = "ok" if max(dx, dy) < 0.02 else ("warn" if max(dx, dy) < 0.05 else "fail")
            rep.add("主点偏差", lvl, "({:.1f},{:.1f}) vs 中心 ({:.1f},{:.1f})，最大偏移 {:.1f}%".format(
                intr["cx"], intr["cy"], intr["width"] / 2.0, intr["height"] / 2.0, 100 * max(dx, dy)))
            if intr.get("dist"):
                rep.stats["distortion"] = intr["dist"]
                rep.warn("COLMAP 估出的畸变非零 {}（训练用原图 + 无畸变内参，如需更严谨请用 "
                         "--use-undistorted-images）".format(intr["dist"]))

    # ---------- 4. 深度图格式与数值 ----------
    bad_mode, zero_frames, arr_stats = [], [], []
    for f in deps:
        a = np.asarray(Image.open(os.path.join(dep_dir, f)))
        if a.ndim != 3 or a.shape[2] < 3:
            bad_mode.append((f, a.shape))
            continue
        v = a[..., 0]
        if (v == 0).mean() > 0:
            zero_frames.append(f)
        arr_stats.append((v.min(), v.max(), v.mean()))
    if bad_mode:
        rep.fail("深度图不是 RGB 三通道：{} 例（如 {}）—— loader 用 [...,0] 取值，L 模式会错位"
                 .format(len(bad_mode), bad_mode[0]))
    else:
        rep.ok("深度图通道", "全部为 RGB")
    if zero_frames:
        rep.fail("{} 帧深度出现 v=0（loader 里 1/v = inf，会污染初始点云）：{}".format(
            len(zero_frames), zero_frames[:5]))
    elif arr_stats:
        mn = np.array(arr_stats)
        rep.ok("深度取值范围", "v∈[{:.0f},{:.0f}]，均值 {:.1f}".format(mn[:, 0].min(), mn[:, 1].max(), mn[:, 2].mean()))

    # ---------- 5. 几何一致性（loader 深度 vs 稀疏点 z） ----------
    obs_path = os.path.join(scene, "poses_work", "obs.npz")
    if not os.path.exists(obs_path):
        rep.warn("缺少 poses_work/obs.npz，跳过几何一致性检查")
    elif deps:
        obs = np.load(obs_path, allow_pickle=True)
        names, xs, ys, zs = obs["names"], obs["x"], obs["y"], obs["z"]
        keep = np.array([n in set(deps) for n in names])
        names, xs, ys, zs = names[keep], xs[keep], ys[keep], zs[keep]
        if names.size > args.plot_points * 10:
            idx = np.random.RandomState(0).choice(names.size, args.plot_points * 10, replace=False)
            names, xs, ys, zs = names[idx], xs[idx], ys[idx], zs[idx]
        dp, dz = [], []
        rng = np.random.RandomState(0)
        for n in rng.permutation(np.unique(names))[:40]:
            sel = np.where(names == n)[0]
            d = np.asarray(Image.open(os.path.join(dep_dir, n)))[..., 0].astype(np.float32) / 255.0
            dep = np.where(d > 0, args.mono_const / np.maximum(d, 1e-6), np.nan)
            h, w = dep.shape
            x = np.round(xs[sel]).astype(int); y = np.round(ys[sel]).astype(int)
            m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            dp.append(dep[y[m], x[m]]); dz.append(zs[sel][m])
        dp = np.concatenate(dp) if dp else np.array([])
        dz = np.concatenate(dz) if dz else np.array([])
        ok = np.isfinite(dp) & np.isfinite(dz) & (dp > 0) & (dz > 0)
        dp, dz = dp[ok], dz[ok]
        if dp.size < 50:
            rep.warn("可用观测太少（{}），无法做几何一致性检查".format(dp.size))
        else:
            ratio = dp / dz
            corr = float(np.corrcoef(np.log(dp), np.log(dz))[0, 1])
            med = float(np.median(ratio))
            within = float(np.mean(np.abs(np.log(ratio / med)) < np.log(1.2)))
            rep.stats["geom"] = {"n": int(dp.size), "ratio_median": med,
                                 "corr_log_depth": corr, "frac_within_20pct": within}
            lvl = "ok" if (corr > 0.5 and 0.85 < med < 1.18) else ("warn" if corr > 0.2 else "fail")
            rep.add("几何一致性（loader 深度 vs 稀疏点 z）", lvl,
                    "n={} 中位比 {:.3f} 相关 {:.3f} ±20% 内 {:.1f}%".format(dp.size, med, corr, 100 * within))
            if corr < 0.2:
                rep.fail("相关性过低", "优先怀疑：深度方向反了（make_monodepth.py --invert）或相机约定写反了")

    return rep


def plot_scene(scene, args, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        C.warn("matplotlib 不可用，跳过绘图：{}".format(e))
        return None

    pb = np.load(os.path.join(scene, "poses_bounds.npy"))
    poses = pb[:, :-2].reshape(-1, 3, 5)
    centers = poses[:, :, 3]

    pts = None
    ply = os.path.join(scene, "sparse_points.ply")
    npy = os.path.join(scene, "poses_work", "sparse_points.npy")
    if os.path.exists(npy):
        pts = np.load(npy)
        meta_path = os.path.join(scene, "poses_meta.json")
        if os.path.exists(meta_path):
            pts = pts * C.read_json(meta_path).get("scale_alpha", 1.0)
        if pts.shape[0] > args.plot_points:
            idx = np.random.RandomState(0).choice(pts.shape[0], args.plot_points, replace=False)
            pts = pts[idx]

    fig = plt.figure(figsize=(14, 5.6))
    titles = ["camera trajectory (world)", "camera trajectory + sparse points (same scale)"]
    for k in range(2):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.set_title(titles[k], fontsize=11)
        if k == 1 and pts is not None:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c="lightsteelblue", alpha=0.5)
        ax.plot(centers[:, 0], centers[:, 1], centers[:, 2], "-o", color="crimson", ms=3, lw=1)
        ax.scatter([centers[0, 0]], [centers[0, 1]], [centers[0, 2]], c="lime", s=60, marker="*",
                   label="frame 0")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.legend(fontsize=8)
        ax.view_init(elev=22, azim=-60)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    C.log("目检图：{}".format(C.rel(out_png)))
    return out_png


def main():
    args = parse_args()
    reports = []
    for scene in args.scene:
        if not os.path.isdir(scene):
            C.die("场景目录不存在：{}".format(scene))
        rep = check_scene(scene, args)
        out = {"scene": rep.scene,
               "created": datetime.datetime.now().isoformat(timespec="seconds"),
               "result": rep.result, "checks": rep.checks, "stats": rep.stats}
        if not args.no_plot and os.path.exists(os.path.join(scene, "poses_bounds.npy")):
            png = plot_scene(scene, args, os.path.join(scene, "validate_plot.png"))
            out["plot"] = C.rel(png) if png else None
        C.write_json(os.path.join(scene, "validate.json"), out)
        C.log("结论：{}  →  {}".format(rep.result, C.rel(os.path.join(scene, "validate.json"))))
        reports.append((rep.scene, rep.result, len([c for c in rep.checks if c["level"] == "fail"])))

    C.log("=" * 78)
    for name, result, n_fail in reports:
        C.log("  {:<16} {:<5} fail={}".format(name, result, n_fail))
    if any(r == "FAIL" for _, r, _ in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
