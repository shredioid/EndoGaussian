"""Training-only S0 observations. No held-out cameras or manual labels are used."""
import math
from functools import lru_cache

import cv2
import numpy as np
import torch
from scipy import ndimage


def prediction(camera):
    value = getattr(camera, 'structure', None)
    if value is None:
        return None
    value = value.detach().cpu().numpy().squeeze().astype(np.float32)
    if value.shape != (camera.image_height, camera.image_width):
        raise ValueError("structure must match the training image dimensions")
    return value if (value >= 0.5).any() else None


def gray_image(camera):
    image = camera.original_image[:3].permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def consistency(gray, mask, neighbors):
    """Optical flow is used to assess predictions, never as validation truth."""
    h, w = gray.shape
    # Bound optical-flow cost on high-resolution sequences.
    ratio = min(1., 480. / max(w, h))
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    src = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    yy, xx = np.indices(src.shape, dtype=np.float32)
    votes = np.zeros_like(xx)
    count = np.zeros_like(xx)

    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)

    for other in neighbors:
        label = prediction(other)
        if label is None:
            continue
        dst = cv2.resize(gray_image(other), size, interpolation=cv2.INTER_AREA)
        f = flow(src, dst)
        x, y = xx + f[..., 0], yy + f[..., 1]
        backward = cv2.remap(flow(dst, src), x, y, cv2.INTER_LINEAR)
        valid = (x >= 0) & (x <= size[0]-1) & (y >= 0) & (y <= size[1]-1)
        valid &= np.linalg.norm(f + backward, axis=-1) < 1.5
        warped = cv2.remap(cv2.resize(label, size), x, y, cv2.INTER_LINEAR)
        valid &= cv2.remap(cv2.resize(other.mask.cpu().numpy().squeeze().astype('uint8'),
                                     size, interpolation=cv2.INTER_NEAREST), x, y, cv2.INTER_NEAREST) > 0
        # Soften subpixel contour mismatches.
        diff = cv2.blur(np.abs(cv2.resize(mask, size) - warped), (3, 3))
        votes += valid * (1. - diff)
        count += valid
    score = np.where(count > 0, votes / np.maximum(count, 1), .3)
    return cv2.resize(score, (w, h))


def boundary_maps(mask, valid, depth, quality, depth_tol):
    """Only connect across edges supported by a continuous visible surface."""
    binary = mask >= .5
    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.morphologyEx(binary.astype('uint8'), cv2.MORPH_GRADIENT, kernel) > 0
    if not boundary.any():
        return None
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype('float32')
    low, high = cv2.erode(depth, kernel), cv2.dilate(depth, kernel)
    surface = (low > 0) & (high - low <= depth_tol * low)
    reliable = cv2.erode(valid.astype('uint8'), kernel).astype(bool) & (quality > .1)
    edge = boundary & reliable & surface
    # Check a wider strip on both sides before using an edge for 3D membership.
    join = edge & cv2.erode(surface.astype('uint8'), kernel).astype(bool)
    dist, nearest = ndimage.distance_transform_edt(~boundary, return_indices=True)
    nearest = tuple(nearest)
    signed = np.where(binary, dist, -dist).astype('float32')
    return signed, edge[nearest], join[nearest]


class TrainingMasks:
    """Keep only a small CPU cache of full resolution supervision maps."""

    def __init__(self, cameras, opt):
        self.reference = cameras[0]
        self.cameras = sorted(cameras, key=lambda c: c.time)
        self.indices = {c.uid: i for i, c in enumerate(self.cameras)}
        self.opt = opt
        self.get = lru_cache(maxsize=16)(self._build)

    def _build(self, uid):
        index = self.indices[uid]
        cam = self.cameras[index]
        mask = prediction(cam)
        if mask is None:
            return None
        gray = gray_image(cam)
        valid = cam.mask.cpu().numpy().squeeze().astype(bool)
        smooth = cv2.GaussianBlur(gray.astype('float32'), (5, 5), 0)
        detail = cv2.blur(np.abs(gray - smooth), (9, 9))
        clarity = np.clip(detail / 3., .3, 1.)
        neighbors = [self.cameras[k] for k in (index-1, index+1)
                     if 0 <= k < len(self.cameras) and abs(self.cameras[k].uid - uid) <= 2]
        quality = consistency(gray, mask, neighbors) * clarity * valid * (gray < 245)
        depth = cam.original_depth.cpu().numpy().squeeze()
        maps = boundary_maps(mask, valid, depth, quality, self.opt.local_depth_tol)
        # The visible foreground still votes on membership even when a fold
        # makes the nearby contour unsuitable for localization or stretching.
        semantic_quality = torch.from_numpy(quality.astype('float32'))
        sigma = max(.5, self.opt.contour_sigma * cam.image_width / 640.)
        if maps is None:
            # Full foreground is a region observation with no visible edge.
            distance = np.full_like(mask, 4 * sigma)
            join = np.zeros_like(valid)
        else:
            distance, edge, join = maps
            quality[(np.abs(distance) <= 3 * sigma) & ~edge] = 0
        radius = math.sqrt(np.count_nonzero((mask >= .5) & valid) / math.pi)
        if radius < 1:
            return None
        label = torch.from_numpy(np.stack([mask, quality, distance]).astype('float32'))
        return label, torch.from_numpy(join), radius, semantic_quality

    def target(self, camera):
        data = self.get(camera.uid)
        return None if data is None else data[0]


def visible_centers(xyz, camera, opacity, tolerance):
    """Center projection and approximate front depth, in camera-space units."""
    ones = torch.ones_like(xyz[:, :1])
    homogeneous = torch.cat([xyz, ones], dim=1)
    clip = homogeneous @ camera.full_proj_transform.to(xyz)
    z = (homogeneous @ camera.world_view_transform.to(xyz))[:, 2]
    uv = clip[:, :2] / clip[:, 3:].clamp_min(1e-8)
    w, h = camera.image_width, camera.image_height
    u, v = (((uv + 1) * .5) * xyz.new_tensor([w, h])).floor().long().T
    valid = (z > camera.znear) & (z < camera.zfar) & (opacity.view(-1) > .01)
    valid &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ids = valid.nonzero().flatten()
    pixel = v[ids] * w + u[ids]
    front = xyz.new_full((h*w,), float('inf'))
    front.scatter_reduce_(0, pixel, z[ids], reduce='amin')
    # Include neighboring pixels so sparse rear centers cannot vote through gaps.
    front = -torch.nn.functional.max_pool2d(-front.view(1, h, w), 3, 1, 1).flatten()
    keep = z[ids] <= (1 + tolerance) * front[pixel]
    return ids[keep], pixel[keep]


def sample_mask(xyz, camera, opacity, data, opt):
    label, join, radius, semantic_quality = data
    ids, pixel = visible_centers(xyz, camera, opacity, opt.local_depth_tol)
    mask, weight, distance = label.to(xyz).flatten(1)[:, pixel]
    observed = xyz.new_zeros((4, len(xyz)))
    observed[0, ids] = mask
    observed[1, ids] = semantic_quality.to(xyz).flatten()[pixel]
    observed[2, ids] = (distance / radius).clamp(-1, 1)
    observed[3, ids] = weight * join.to(xyz.device).flatten()[pixel]
    return observed.cpu()


def capped(weights, blocks):
    result = weights.clone()
    for block in blocks.unique():
        rows = blocks == block
        result[rows] /= weights[rows].sum(0).clamp_min(1.)
    return result


def weighted_median(values, weights):
    sorted_values, order = values.sort(0)
    cumulative = weights.gather(0, order).cumsum(0)
    index = (cumulative >= .5 * cumulative[-1]).long().argmax(0, keepdim=True)
    return sorted_values.gather(0, index).squeeze(0)


def fuse_observations(observations, blocks, opt, device):
    """Chunk across points so the full frame x point array need not live on GPU."""
    blocks = blocks.to(device)
    result = []
    for start in range(0, observations[0].shape[-1], 32768):
        pred, wp, dist, wd = torch.stack(
            [item[:, start:start + 32768] for item in observations], 1).to(device)
        wp, wd = capped(wp, blocks), capped(wd, blocks)
        # Continuous semantic target, binary ties remain unknown.
        p = (pred * wp).sum(0) / wp.sum(0).clamp_min(1e-8)
        known = (wp.sum(0) > 0) & ((p - .5).abs() > .05)
        s = weighted_median(dist, wd)
        mad = weighted_median((dist - s).abs(), wd)
        c = (wd.sum(0) / opt.local_support).clamp_max(1) * (-mad / opt.local_tau).exp()
        c = c * known * (((s >= 0) == (p >= .5)) | (s == 0))
        result.append(torch.stack([p, known.float(), s, c]))
    return torch.cat(result, dim=1)
