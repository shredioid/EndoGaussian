"""S0 motion heads and losses. All graph indices refer to the full Gaussian set."""
import torch
from torch import nn
import torch.nn.functional as F


def band_weights(distance, width):
    z = ((distance / width + 1) * 0.5).clamp(0, 1)
    a = z.square() * (3 - 2 * z)
    return a, (4 * a * (1 - a)).square()


def fit_pose(reference, current, center, weights):
    """Weighted Kabsch; translation is relative to the fixed core center."""
    w = weights[:, None] / weights.sum().clamp_min(1e-8)
    x, y = (reference * w).sum(0), (current * w).sum(0)
    u, _, vh = torch.linalg.svd(((reference - x) * w).T @ (current - y))
    correction = torch.ones_like(x)
    correction[-1] = torch.linalg.det(vh.T @ u.T).sign()
    rotation = (vh.T * correction) @ u.T
    shift = y - center - rotation @ (x - center)
    return torch.cat([rotation[:2].reshape(-1), shift])


def interpolate_pose(state, t):
    times = state['times']
    anchors = state['poses']
    if len(times) == 1:
        return anchors[0]
    right = torch.searchsorted(times, t).clamp(1, len(times) - 1)
    left = right - 1
    fraction = (t - times[left]) / (times[right] - times[left])
    return torch.lerp(anchors[left], anchors[right], fraction.clamp(0, 1))


def rotation_matrix(rows):
    # Continuous 6D representation, two rows followed by their cross product.
    a, b = rows.reshape(2, 3).unbind()
    x = F.normalize(a, dim=0)
    y = F.normalize(b - b.dot(x) * x, dim=0)
    return torch.stack([x, y, torch.cross(x, y, dim=0)])


def robust(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def average(error, weight):
    return (error * weight).sum() / weight.sum().clamp_min(1e-8)


class LocalMotion(nn.Module):
    """Reuse the original pos_deform prediction as the tissue candidate."""

    def __init__(self, width):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(width + 1, 64), nn.ReLU(), nn.Linear(64, 9))
        self.core = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 3))
        self.boundary = nn.Sequential(
            nn.Linear(width + 4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
        # Construct after deform_network.apply so its Xavier pass cannot undo this.
        for head in (self.pose, self.core, self.boundary):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, hidden, tissue, time, state, active):
        # The rasterizer sends just the deformable subset. Pools and per-point
        # values use the same ordering; regularizers later use full indices.
        core = state['core'][active]
        band = state['band'][active]
        confidence = state['confidence'][active]
        a, b = state['a'][active], state['b'][active]
        ref = state['reference'][active]
        scale, center = state['scale'], state['center']
        weights = confidence[core]
        pooled = (hidden[core] * weights[:, None]).sum(0) / weights.sum().clamp_min(1e-8)
        t = time[0, 0]
        update = self.pose(torch.cat([pooled, t.view(1)]))
        base = interpolate_pose(state, t)
        moving = (t != state['ref_time']).to(t.dtype)
        rotation = rotation_matrix(base[:6] + moving * update[:6])
        shift = base[6:] + moving * scale * update[6:]
        delta = moving * state['core_limit'] * self.core(hidden).tanh()
        candidate = (ref - center) @ rotation.T + center + shift + scale * delta
        result = torch.lerp(tissue, candidate, (a * confidence)[:, None])

        features = torch.cat([hidden[band], state['distance'][active][band, None],
                              (candidate[band] - tissue[band]) / scale], dim=-1)
        offset = state['band_limit'] * self.boundary(features).tanh()
        gate = b[band] * confidence[band]
        result[band] = result[band] + (scale * gate[:, None]) * offset
        return result, dict(rotation=rotation, core_res=robust(delta[core]).sum(-1).mean(),
                            band_res=average(robust(offset).sum(-1), gate))


def log_stretch(xyz, reference, i, j):
    current = (xyz[i] - xyz[j]).norm(dim=-1)
    initial = (reference[i] - reference[j]).norm(dim=-1)
    return ((current + 1e-8) / (initial + 1e-8)).log()


def geometry_losses(xyz, state, aux, opt):
    ref = state['reference']
    core_loss = aux['core_res']
    if state['core_edges'].numel():
        i, j = state['core_edges'].T
        rest = ref[i] - ref[j]
        err = xyz[i] - xyz[j] - rest @ aux['rotation'].T
        core_loss = core_loss + robust(err / rest.norm(dim=-1, keepdim=True).clamp_min(1e-8)).sum(-1).mean()

    i, j, k = state['triples'].T
    mismatch = log_stretch(xyz, ref, i, j) - log_stretch(xyz, ref, j, k)
    jump = average(robust(mismatch), state['triple_weight'])
    i, j = state['band_edges'].T
    e = log_stretch(xyz, ref, i, j)
    lo, hi = e.new_tensor([opt.stretch_min, opt.stretch_max]).log()
    outside = F.relu(lo - e).square() + F.relu(e - hi).square()
    return dict(core=core_loss, jump=jump, stretch=outside.sum() / max(1, e.numel()),
                residual=aux['band_res'])


def mask_losses(channels, target, opt):
    """Red = membership mass, green = known mass, blue = total coverage."""
    mass, known, total = channels
    coverage = (total.detach() > 0.1) & (known.detach() > 0.5 * total.detach())
    prob = (mass / known.clamp_min(1e-6)).clamp(1e-6, 1 - 1e-6)
    mask, quality, distance = target.to(device=prob.device, dtype=prob.dtype).unbind()
    valid = coverage & (quality > 0)
    sigma = max(0.5, opt.contour_sigma * mask.shape[-1] / 640.)
    near = distance.abs() <= 3 * sigma

    def bce(label, select):
        loss = F.binary_cross_entropy(prob, label, reduction='none')
        return (loss * quality * select).sum() / select.sum().clamp_min(1)

    contour = bce(torch.sigmoid(distance / sigma), valid & near)
    region = valid & ~near
    fg, bg = region & (mask >= 0.5), region & (mask < 0.5)
    count = fg.any().float() + bg.any().float()
    balanced = (bce(mask, fg) + bce(mask, bg)) / count.clamp_min(1)
    return dict(contour=contour, region=balanced)


def local_loss(rendered, state, target, opt):
    terms = {}
    if 'local_aux' in rendered:
        terms.update(geometry_losses(rendered['means3D_final'], state, rendered['local_aux'], opt))
    if 'semantic' in rendered:
        terms.update(mask_losses(rendered['semantic'], target, opt))
    return sum(getattr(opt, 'local_' + key + '_weight') * value for key, value in terms.items()), terms
