#
# C3VD / C3VDv2 native dataset reader for EndoGaussian
# ----------------------------------------------------
# C3VDv2 (Colonoscopy 3D Video Dataset v2, JHU Durr Lab, CC BY 4.0):
#   per sequence folder:
#     rgb/NNNN.png            raw (distorted) frames from a spherical-omnidirectional
#                             (Scaramuzza) scope, 1350x1080, black border already cropped
#     depth/NNNN_depth.tiff   GT depth along the camera Z axis, 0-100 mm, 16-bit linear
#                             (registered videos v1-v3 only)
#     pose.txt                per-frame flattened row-major camera-to-world 4x4,
#                             16 floats per line
#     camera_intrinsics.txt   optional spherical-omnidirectional intrinsics
#                             (falls back to the official C3VDv2 calibration)
#     coverage_mesh.obj       optional GT mesh (registered videos)
#
# The 3DGS rasterizer is pinhole-only, so this reader undistorts the
# omnidirectional frames to a pinhole camera on the fly (K = [a0, a0, cx, cy]).
# The initial point cloud comes from GT depth (registered videos), or from a
# user-provided points3d.ply / an OBJ mesh when depth is unavailable
# (screening / deformation videos). C3VDv2 provides no tissue mask -> all-ones mask.
import os
import json
import glob

import numpy as np
import cv2
import torch
from PIL import Image
from tqdm import tqdm
from torchvision import transforms as T
from scene.cameras import Camera
from utils.graphics_utils import focal2fov

# Official C3VDv2 Olympus CF-HQ190L spherical-omnidirectional intrinsics
# (from DurrLab/C3VD utils/exampleDataLoader.py).
C3VD_DEFAULT_INTRINSICS = {
    "width": 1350,
    "height": 1080,
    "cx": 678.544839263292,
    "cy": 542.975887548343,
    "a0": 769.243600037458,
    "a1": 0.0,
    "a2": -0.000812770624150226,
    "a3": 6.25674244578925e-07,
    "a4": -1.19662182144280e-09,
    "c": 0.999986882249990,
    "d": 0.00288273829525059,
    "e": -0.00296316513429569,
}


def load_c3vd_intrinsics(datadir, override_path=None):
    """Load Scaramuzza omnidirectional intrinsics.

    Priority: explicit override path > <datadir>/camera_intrinsics.txt >
    <datadir>/camera_intrinsics.json > official C3VDv2 defaults.
    Missing keys are filled from the defaults.
    """
    intrin = dict(C3VD_DEFAULT_INTRINSICS)
    candidates = []
    if override_path:
        candidates.append(override_path)
    else:
        candidates.append(os.path.join(datadir, "camera_intrinsics.txt"))
        candidates.append(os.path.join(datadir, "camera_intrinsics.json"))
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            loaded = _parse_intrinsics_file(path)
            intrin.update(loaded)
            print(f"[C3VD] intrinsics loaded from {path}")
            return intrin
        except Exception as e:
            print(f"[C3VD] failed to parse intrinsics from {path} ({e}); trying next / defaults")
    print("[C3VD] no usable camera_intrinsics file; using official C3VDv2 defaults")
    return intrin


def _parse_intrinsics_file(path):
    with open(path, "r") as f:
        text = f.read().strip()
    if path.lower().endswith(".json"):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("intrinsics JSON must be a dict")
        return {str(k): float(v) for k, v in data.items()}
    # text layout: "key value", "key=value", or a single row of numbers
    loaded, nums = {}, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            loaded[k.strip()] = float(v.strip())
        else:
            toks = line.replace(",", " ").split()
            if len(toks) == 2:
                try:
                    loaded[toks[0].strip()] = float(toks[1])
                except ValueError:
                    nums.extend(float(t) for t in toks)
            else:
                nums.extend(float(t) for t in toks)
    if nums and not loaded:
        keys = ["width", "height", "cx", "cy", "a0", "a1", "a2", "a3", "a4", "c", "d", "e"]
        if len(nums) == len(keys):
            loaded = dict(zip(keys, nums))
        elif len(nums) == 9:
            loaded = dict(zip(["cx", "cy", "a0", "a1", "a2", "a3", "a4", "c", "d"], nums))
        else:
            raise ValueError(f"unrecognized numeric intrinsics layout ({len(nums)} values)")
    return loaded


def generate_omni_ray_map(intrin):
    """Per-pixel normalized ray directions for the Scaramuzza omnidirectional model."""
    W, H = int(intrin["width"]), int(intrin["height"])
    ix, iy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    ux, uy = ix - intrin["cx"], iy - intrin["cy"]
    stretch = np.array([[intrin["c"], intrin["d"]], [intrin["e"], 1.0]])
    inv_stretch = np.linalg.inv(stretch)
    uvp = np.einsum("ab,bhw->ahw", inv_stretch, np.stack([ux, uy]))
    rho = np.sqrt(uvp[0] ** 2 + uvp[1] ** 2)
    z = (intrin["a0"] + intrin["a1"] * rho + intrin["a2"] * rho ** 2 +
         intrin["a3"] * rho ** 3 + intrin["a4"] * rho ** 4)
    rays = np.stack([uvp[0], uvp[1], z])
    norms = np.linalg.norm(rays, axis=0)
    norms[norms == 0] = 1.0
    return rays / norms  # (3, H, W)


def build_pinhole_undistort(intrin):
    """Pinhole K + dst->src remap maps that undistort the omni frames to a pinhole camera.

    The pinhole focal equals a0 (the omni ray model's central slope), and the principal
    point equals the omni center, so the undistorted image preserves the central geometry.
    Returns (K, map_x, map_y, valid_mask) with map_x/map_y float32 for cv2.remap.
    """
    W, H = int(intrin["width"]), int(intrin["height"])
    fx = fy = float(intrin["a0"])
    cx, cy = float(intrin["cx"]), float(intrin["cy"])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    ix, iy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = generate_omni_ray_map(intrin)
    rz = rays[2]
    safe = np.abs(rz) > 1e-9
    px = np.full((H, W), -1.0, dtype=np.float64)
    py = np.full((H, W), -1.0, dtype=np.float64)
    px[safe] = fx * rays[0][safe] / rz[safe] + cx
    py[safe] = fy * rays[1][safe] / rz[safe] + cy

    # forward map: omni pixel -> pinhole pixel; invert via scatter keeping the
    # omni source closest to each destination pixel center.
    pxr = np.round(px).astype(np.int64)
    pyr = np.round(py).astype(np.int64)
    valid = (pxr >= 0) & (pxr < W) & (pyr >= 0) & (pyr < H)
    disp = np.abs(px - pxr) + np.abs(py - pyr)
    dest = (pyr[valid] * W + pxr[valid]).astype(np.int64)
    src = (iy[valid] * W + ix[valid]).astype(np.int64)
    order = np.lexsort((disp[valid], dest))  # primary: dest, secondary: displacement
    dest_s, src_s = dest[order], src[order]
    keep = np.empty(dest_s.size, dtype=bool)
    keep[0] = True
    keep[1:] = dest_s[1:] != dest_s[:-1]
    map_flat = np.full(W * H, -1, dtype=np.int64)
    map_flat[dest_s[keep]] = src_s[keep]
    map_x = np.where(map_flat < 0, 0, map_flat % W).reshape(H, W).astype(np.float32)
    map_y = np.where(map_flat < 0, 0, map_flat // W).reshape(H, W).astype(np.float32)
    valid_mask = (map_flat >= 0).reshape(H, W)
    return K, map_x, map_y, valid_mask


def load_poses(path):
    """Parse pose.txt: one 16-float row-major camera-to-world 4x4 per line."""
    poses = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = np.array(line.replace(",", " ").split(), dtype=float)
            if vals.size != 16:
                raise ValueError(f"pose line has {vals.size} values (expected 16): {line[:80]}")
            poses.append(vals.reshape(4, 4))
    if not poses:
        raise ValueError(f"no poses found in {path}")
    return poses


def load_depth_mm(path):
    """Load a C3VDv2 16-bit depth tiff -> float32 mm map (NaN where invalid)."""
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        depth = np.array(Image.open(path))
    depth = depth.astype(np.float32)
    depth = np.where((depth == 0) | (depth == 65535), np.nan, depth)
    return depth / 65535.0 * 100.0  # 0..100 mm, NaN = invalid


class C3VD_Dataset(object):
    def __init__(self, datadir, downsample=1.0, test_every=8, mode="binocular",
                 init_pts=200_000, intrinsics_path=None, reference_frame=0):
        self.root_dir = datadir
        self.downsample = downsample
        self.mode = mode
        self.init_pts = init_pts
        self.transform = T.ToTensor()

        # intrinsics + pinhole undistortion maps (built at full resolution)
        self.intrinsics = load_c3vd_intrinsics(datadir, intrinsics_path)
        K0, self.map_x, self.map_y, self.valid_mask = build_pinhole_undistort(self.intrinsics)
        W0, H0 = int(self.intrinsics["width"]), int(self.intrinsics["height"])
        self.img_wh = (int(W0 / downsample), int(H0 / downsample))
        self.K = K0.copy()
        self.K[0, 0] *= downsample
        self.K[1, 1] *= downsample
        self.K[0, 2] *= downsample
        self.K[1, 2] *= downsample
        self.focal = (float(self.K[0, 0]), float(self.K[1, 1]))

        # frames
        self.image_paths = sorted(glob.glob(os.path.join(datadir, "rgb", "*.png")))
        if not self.image_paths:
            raise RuntimeError(f"[C3VD] no rgb/*.png found under {datadir}")
        self.depth_paths = sorted(glob.glob(os.path.join(datadir, "depth", "*_depth.tiff")))
        self.has_depth = len(self.depth_paths) == len(self.image_paths)
        if not self.has_depth:
            print(f"[C3VD] depth folder missing/partial ({len(self.depth_paths)}/{len(self.image_paths)}): "
                  "depth supervision & depth-based init points disabled")

        # poses
        self.poses_c2w = load_poses(os.path.join(datadir, "pose.txt"))
        if len(self.poses_c2w) != len(self.image_paths):
            raise ValueError(f"[C3VD] #poses {len(self.poses_c2w)} != #images {len(self.image_paths)}")
        n = len(self.image_paths)
        self.train_idxs = [i for i in range(n) if (i - 1) % test_every != 0]
        self.test_idxs = [i for i in range(n) if (i - 1) % test_every == 0]
        self.video_idxs = list(range(n))
        if reference_frame not in self.train_idxs:
            raise ValueError("reference_frame must belong to the training split")
        self.train_idxs.remove(reference_frame)
        self.train_idxs.insert(0, reference_frame)

        # poses -> repo (R, T) convention (w2c with R stored transposed, see EndoNeRF_Dataset)
        self.image_poses = []
        for c2w in self.poses_c2w:
            w2c = np.linalg.inv(c2w)
            _R = w2c[:3, :3].T
            _T = w2c[:3, -1]
            self.image_poses.append((_R, _T))
        self.image_times = np.linspace(0.0, 1.0, n)
        self.maxtime = 1.0
        self.mesh_paths = sorted(glob.glob(os.path.join(datadir, "*.obj")))

    # ---------- image / depth helpers ----------
    def _undistort(self, arr, nearest=False):
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.remap(arr, self.map_x, self.map_y, interpolation=interp)

    def _load_undistorted_rgb(self, idx):
        img = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        img = self._undistort(img)
        if self.downsample != 1.0:
            img = cv2.resize(img, self.img_wh, interpolation=cv2.INTER_AREA)
        return img.astype(np.float32) / 255.0

    def _load_undistorted_depth(self, idx):
        depth = load_depth_mm(self.depth_paths[idx])
        depth = self._undistort(depth, nearest=True)
        if self.downsample != 1.0:
            depth = cv2.resize(depth, self.img_wh, interpolation=cv2.INTER_NEAREST)
        return np.nan_to_num(depth, nan=0.0)

    # ---------- CameraInfo generation ----------
    def format_infos(self, split):
        cameras = []
        if split == "train":
            idxs = self.train_idxs
        elif split == "test":
            idxs = self.test_idxs
        else:
            idxs = self.video_idxs
        for idx in tqdm(idxs):
            color = self._load_undistorted_rgb(idx)
            image = self.transform(color)  # [3, H, W] in [0, 1]
            if self.has_depth:
                depth = self._load_undistorted_depth(idx)
                valid = depth != 0
                if valid.any():
                    close_depth = np.percentile(depth[valid], 3.0)
                    inf_depth = np.percentile(depth[valid], 99.8)
                    depth = np.clip(depth, close_depth, inf_depth)
            else:
                depth = np.zeros((self.img_wh[1], self.img_wh[0]), dtype=np.float32)
            depth = torch.from_numpy(depth)
            mask = torch.ones((1, self.img_wh[1], self.img_wh[0]), dtype=torch.bool)
            R, T = self.image_poses[idx]
            FovX = focal2fov(self.focal[0], self.img_wh[0])
            FovY = focal2fov(self.focal[1], self.img_wh[1])
            cameras.append(Camera(colmap_id=idx, R=R, T=T, FoVx=FovX, FoVy=FovY,
                                  image=image, depth=depth, mask=mask, gt_alpha_mask=None,
                                  image_name=f"{idx}", uid=idx, data_device=torch.device("cuda"),
                                  time=float(self.image_times[idx]), Znear=None, Zfar=None,
                                  structure=None))
        return cameras

    # ---------- initial point cloud ----------
    def get_init_pts(self, sampling="random", max_pts=200_000):
        if self.has_depth:
            pts_total, colors_total = [], []
            for idx in self.train_idxs:
                depth = self._load_undistorted_depth(idx)
                color = self._load_undistorted_rgb(idx)
                pts, colors = self.get_pts_cam(depth, color)
                if pts.shape[0] == 0:
                    continue
                pts = self.get_pts_wld(pts, self.image_poses[idx])
                num = pts.shape[0]
                n_sel = max(1, int(0.01 * num))
                if sampling == "fps":
                    import fpsample
                    sel = fpsample.bucket_fps_kdline_sampling(pts, n_sel, h=3)
                else:
                    sel = np.random.choice(num, n_sel, replace=False)
                pts_total.append(pts[sel])
                colors_total.append(colors[sel])
            if not pts_total:
                raise RuntimeError("[C3VD] no valid depth points for initialization")
            pts_total = np.concatenate(pts_total, axis=0)
            colors_total = np.concatenate(colors_total, axis=0)
            if pts_total.shape[0] > max_pts:
                sel = np.random.choice(pts_total.shape[0], max_pts, replace=False)
                pts_total, colors_total = pts_total[sel], colors_total[sel]
            normals = np.zeros((pts_total.shape[0], 3))
            return pts_total, colors_total, normals, None

        # no depth: prefer a user-provided ply, then an OBJ mesh
        ply = os.path.join(self.root_dir, "points3d.ply")
        if os.path.exists(ply):
            from scene.dataset_readers import fetchPly
            pcd = fetchPly(ply)
            pts = np.asarray(pcd.points, dtype=np.float32)
            colors = np.asarray(pcd.colors, dtype=np.float32)
            if pts.shape[0] > max_pts:
                sel = np.random.choice(pts.shape[0], max_pts, replace=False)
                pts, colors = pts[sel], colors[sel]
            return pts, colors, np.zeros((pts.shape[0], 3)), None
        for mpath in self.mesh_paths:
            try:
                import open3d as o3d
                mesh = o3d.io.read_triangle_mesh(mpath)
                sample = mesh.sample_points_uniformly(number_of_points=max_pts)
                pts = np.asarray(sample.points, dtype=np.float32)
                col = np.asarray(sample.colors, dtype=np.float32)
                if col.size == 0:
                    col = np.full_like(pts, 0.8)
                return pts, col, np.zeros((pts.shape[0], 3)), None
            except Exception as e:
                print(f"[C3VD] mesh sampling failed for {mpath}: {e}")
        raise RuntimeError(
            "[C3VD] no GT depth, no points3d.ply, and no OBJ mesh -> cannot initialize the "
            "point cloud. Run COLMAP SfM (convert.py) on rgb/ or provide points3d.ply / a mesh."
        )

    def get_pts_cam(self, depth, color):
        W, H = self.img_wh
        fx, fy = self.focal
        cx, cy = self.K[0, 2], self.K[1, 2]
        i, j = np.meshgrid(np.linspace(0, W - 1, W), np.linspace(0, H - 1, H))
        Z = depth
        X = (i - cx) / fx * Z
        Y = (j - cy) / fy * Z
        pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        colors = color.reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=1) & (Z.reshape(-1) != 0)
        return pts[valid], colors[valid]

    def get_pts_wld(self, pts, pose):
        R, T = pose
        R = np.transpose(R)
        w2c = np.concatenate((R, T[..., None]), axis=-1)
        w2c = np.concatenate((w2c, np.array([[0, 0, 0, 1]])), axis=0)
        c2w = np.linalg.inv(w2c)
        pts_h = np.concatenate((pts, np.ones((pts.shape[0], 1))), axis=-1)
        return np.transpose(c2w @ np.transpose(pts_h))[:, :3]

    def get_maxtime(self):
        return self.maxtime
