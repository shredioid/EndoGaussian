"""One-shot partition of the warmed-up Gaussians (scheme 1)."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from scene.local_motion import band_weights, fit_pose
from scene.local_observations import fuse_observations, sample_mask


def surface_graph(reference, distance, confidence, core, band, visibility, k):
    """Mutual k-NN with tangent, co-visibility and sampling-density checks."""
    points = reference.cpu().numpy()
    s = distance.cpu().numpy()
    supported = confidence.cpu().numpy() > 0
    in_band = band.cpu().numpy()
    in_core = core.cpu().numpy()
    n = len(points)
    k = min(k, n - 1)
    gaps, neighbors = cKDTree(points).query(points, k=k + 1)
    gaps, neighbors = gaps[:, 1:], neighbors[:, 1:]
    normals = np.empty_like(points)
    for start in range(0, n, 16384):
        sl = slice(start, start + 16384)
        diff = points[neighbors[sl]] - points[sl, None, :]
        normals[sl] = np.linalg.eigh(diff.transpose(0, 2, 1) @ diff)[1][:, :, 0]

    # Bit sets encode which (at most 64) sampled views saw each point.
    visibility = visibility.cpu().numpy().view(np.uint64)
    spacing = np.maximum(np.median(gaps, axis=1), 1.e-8)
    edges, triples = [], []
    for start in range(0, n, 8192):
        sl = slice(start, start + 8192)
        j = np.arange(start, min(start + 8192, n))[:, None]
        v = neighbors[sl]
        length = gaps[sl]
        unit = (points[v] - points[j]) / np.maximum(length[..., None], 1.e-8)
        ok = (length > 1.e-8) & (length < 2.5 * np.minimum(spacing[j], spacing[v]))
        ok &= supported[j] & supported[v] & ((visibility[j] & visibility[v]) != 0)
        ok &= (neighbors[v] == j[..., None]).any(-1)
        ok &= np.abs((normals[j] * normals[v]).sum(-1)) > 0.7
        ok &= np.abs((unit * normals[j]).sum(-1)) < 0.6
        ok &= np.abs((unit * normals[v]).sum(-1)) < 0.6
        rows, cols = np.where(ok & (j < v))
        edges.append(np.stack([j[rows, 0], v[rows, cols]], 1))

        # A middle point can have several candidate edges. Select one pair
        # with opposite signs, similar lengths and near-opposite directions.
        rows = np.flatnonzero(in_band[sl])
        if not rows.size:
            continue
        d = length[rows]
        ratio = np.minimum(d[:, :, None], d[:, None, :]) / np.maximum(
            np.maximum(d[:, :, None], d[:, None, :]), 1.e-8)
        angle = -(unit[rows] @ unit[rows].transpose(0, 2, 1))
        lo = ok[rows] & (s[v[rows]] < np.minimum(0, s[j[rows]]))
        hi = ok[rows] & (s[v[rows]] > np.maximum(0, s[j[rows]]))
        good = lo[:, :, None] & hi[:, None, :] & (angle > 0.75) & (ratio > 0.5)
        score = np.where(good, angle * ratio, 0).reshape(len(rows), -1)
        valid = score.max(1) > 0
        a, b = np.divmod(score[valid].argmax(1), k)
        r = rows[valid]
        triples.append(np.stack([v[r, a], j[r, 0], v[r, b]], 1))

    edges = np.concatenate(edges)
    triples = np.concatenate(triples) if triples else np.empty((0, 3), dtype=np.int64)
    core_edges = edges[in_core[edges].all(1)]
    band_edges = edges[in_band[edges].any(1)]
    return [torch.as_tensor(x, device=reference.device, dtype=torch.long)
            for x in (core_edges, band_edges, triples)]


def warm_positions(model, camera, subset=None):
    xyz = model.get_xyz
    index = model._deformation_table if subset is None else subset
    times = xyz.new_full((len(xyz[index]), 1), camera.time)
    moved = model._deformation(xyz[index], model._scaling[index], model._rotation[index],
                               model._opacity[index], times)[0]
    if subset is not None:
        return moved
    result = xyz.clone()
    result[index] = moved
    return result


@torch.no_grad()
def build_partition(model, masks, opt):
    """Do not render or mutate densification statistics during the switch."""
    cameras = masks.cameras
    reference_cam = masks.reference  # same as coarse, even when not frame zero
    candidates = [cam for cam in cameras if cam.structure is not None and cam.structure.max() >= .5]
    if not candidates:
        print("[S0] No positive training masks; continuing with the original field.")
        return {}
    if len(candidates) > opt.local_views:
        chosen = np.linspace(0, len(candidates) - 1, opt.local_views).round().astype(int)
        candidates = [candidates[i] for i in chosen]

    xyz = model.get_xyz
    visibility = torch.zeros(len(xyz), device=xyz.device, dtype=torch.long)
    observations, blocks, used = [], [], []
    for cam in candidates:
        data = masks.get(cam.uid)
        if data is None:
            continue
        sample = sample_mask(warm_positions(model, cam), cam, model.get_opacity, data, opt)
        if not sample[1].any():
            continue
        visibility |= (sample[3].to(xyz.device) > 0).long() << len(used)
        observations.append(sample)
        blocks.append(cam.uid // opt.local_block_frames)
        used.append(cam)
    if not used:
        print("[S0] No usable views; keeping the original field.")
        return {}

    p, known, s, conf = fuse_observations(observations, torch.tensor(blocks), opt, xyz.device)
    del observations
    if not (known.bool() & (p > .5)).any():
        print("[S0] No supported foreground; keeping the original field.")
        return {}
    state = dict(known=known, probability=p, distance=s, confidence=conf)
    a, b = band_weights(s, opt.local_width)
    active = model._deformation_table
    core = (conf >= opt.local_core_conf) & (s >= opt.local_width) & active
    band = (b > 0) & (conf > 0) & active
    print("[S0] views={}, core={}, band={}".format(len(used), int(core.sum()), int(band.sum())))
    if core.sum() < 6 or not band.any():
        print("[S0] Insufficient support for three regions; using semantic supervision only.")
        return state

    ref = warm_positions(model, reference_cam)
    weights = conf[core]
    center = (ref[core] * weights[:, None]).sum(0) / weights.sum()
    centered = ref[core] - center
    scale = torch.quantile(centered.norm(dim=-1), .9)
    eigen = torch.linalg.eigvalsh(centered.T @ centered)
    if scale < 1e-7 or eigen[1] < 1e-5 * eigen[2]:
        print("[S0] Degenerate core; using semantic supervision only.")
        return state
    core_edges, band_edges, triples = surface_graph(
        ref, s, conf * active, core, band, visibility, opt.local_neighbors)
    if not len(band_edges):
        print("[S0] No connected band; using semantic supervision only.")
        return state

    # Compact rigid warm start at sampled training times. Interpolate between
    # knots during fitting and rendering. Never query a test camera here.
    core_ids = core.nonzero().flatten()
    core_ids = core_ids[::max(1, len(core_ids) // 4096)]
    knots = sorted([reference_cam] + [cam for cam in used if cam.time != reference_cam.time],
                   key=lambda cam: cam.time)
    poses = []
    for cam in knots:
        current = warm_positions(model, cam, core_ids)
        poses.append(fit_pose(ref[core_ids], current, center, conf[core_ids]))
    poses[knots.index(reference_cam)] = xyz.new_tensor([1, 0, 0, 0, 1, 0, 0, 0, 0])
    print("[S0] {} core edges, {} band edges, {} triples".format(
        len(core_edges), len(band_edges), len(triples)))
    state.update(reference=ref, center=center, scale=scale, core=core, band=band, a=a, b=b,
                 core_edges=core_edges, band_edges=band_edges, triples=triples,
                 triple_weight=conf[triples].min(1).values * b[triples[:, 1]],
                 poses=torch.stack(poses), times=xyz.new_tensor([c.time for c in knots]),
                 ref_time=reference_cam.time, core_limit=opt.local_core_limit,
                 band_limit=opt.local_band_limit)
    return state
