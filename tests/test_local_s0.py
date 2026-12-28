"""CPU checks: python -m unittest discover -s tests -p test_local_s0.py"""
import argparse
from collections import namedtuple
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from arguments import ModelHiddenParams, OptimizationParams

# Import the real PyTorch modules without importing the CUDA-only Scene entrypoint.
package = ModuleType("scene")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "scene")]
with patch.dict(sys.modules, {"scene": package}):
    from scene.deformation import deform_network
    from scene.local_motion import (band_weights, fit_pose, geometry_losses,
                                    mask_losses, rotation_matrix)
    from scene.local_observations import (TrainingMasks, boundary_maps,
                                          fuse_observations, visible_centers)
    from scene.local_partition import build_partition
    with patch.dict(sys.modules, {
        "plyfile": SimpleNamespace(PlyData=object, PlyElement=object),
        "simple_knn._C": SimpleNamespace(distCUDA2=None),
        "scene.regulation": SimpleNamespace(compute_plane_smoothness=None),
    }):
        from scene.gaussian_model import GaussianModel
        with patch.dict(sys.modules, {"diff_gaussian_rasterization": Mock()}):
            import gaussian_renderer


def options():
    parser = argparse.ArgumentParser()
    ModelHiddenParams(parser)
    OptimizationParams(parser)
    opt = parser.parse_args([])
    opt.local_block_frames = 1
    opt.local_width = .25
    opt.use_local_deformation = True
    opt.multires = [1]
    opt.kplanes_config = dict(opt.kplanes_config, resolution=[8, 8, 8, 4],
                              output_coordinate_dim=4)
    opt.net_width = 8
    return opt


def make_scene(opt):
    torch.manual_seed(7)
    size = 48
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    label = ((x - 24).square() + (y - 24).square() < 15**2).float()[None]
    image = torch.rand(3, size, size) * .7
    views = [SimpleNamespace(uid=t, time=t / 5., original_image=image, structure=label,
                             image_height=size, image_width=size, znear=.01, zfar=2.,
                             original_depth=torch.ones(size, size, 1),
                             mask=torch.ones_like(label, dtype=torch.bool),
                             full_proj_transform=torch.eye(4), world_view_transform=torch.eye(4))
             for t in [2, 0, 1, 3, 4]]
    points = torch.stack([(x + .5) / 24 - 1, (y + .5) / 24 - 1, torch.ones_like(x)], -1)
    xyz = points.reshape(-1, 3)
    n = len(xyz)
    net = deform_network(opt)
    # The deterministic fixture is static. Motion gradients are tested below.
    torch.nn.init.zeros_(net.deformation_net.pos_deform[-1].weight)
    torch.nn.init.zeros_(net.deformation_net.pos_deform[-1].bias)
    active = torch.ones(n, dtype=torch.bool)
    active[::17] = False
    model = SimpleNamespace(get_xyz=xyz, get_opacity=torch.ones(n, 1),
                            _opacity=torch.zeros(n, 1), _deformation_table=active,
                            _scaling=torch.zeros(n, 3), _rotation=torch.zeros(n, 4),
                            _deformation=net)
    return views, model


class TestLocalMotion(unittest.TestCase):
    def test_semantic_pass_reuses_centers(self):
        opt = options()
        views, field = make_scene(opt)
        model = GaussianModel(0, opt)
        model._xyz = field.get_xyz
        model._deformation = field._deformation
        model._deformation_table = field._deformation_table
        model._scaling = torch.nn.Parameter(field._scaling)
        model._rotation = torch.nn.Parameter(field._rotation)
        model._opacity = torch.nn.Parameter(field._opacity)
        model._deformation_accum = torch.zeros_like(model._xyz)
        model.local_state = build_partition(field, TrainingMasks(views, opt), opt)
        view = views[-1]
        view.FoVx = view.FoVy = 1.
        view.camera_center = torch.zeros(3)
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
        calls = []

        def settings(**kwargs):
            return namedtuple('Settings', kwargs.keys())(**kwargs)

        def rasterizer(raster_settings):
            def rasterize(**kwargs):
                calls.append((raster_settings, kwargs))
                points = kwargs['means3D']
                return points.T, torch.ones(len(points)), points[:, 2]
            return rasterize

        net = model._deformation.deformation_net
        with patch.object(gaussian_renderer, 'GaussianRasterizationSettings', settings), \
                patch.object(gaussian_renderer, 'GaussianRasterizer', rasterizer), \
                patch.object(net, 'query_time', wraps=net.query_time) as query:
            output = gaussian_renderer.render(view, model, pipe, torch.ones(3),
                                              override_color=model._xyz, render_semantic=True)
            self.assertEqual(query.call_count, 1)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][1]['means3D'], calls[1][1]['means3D'])
        self.assertFalse(calls[1][0].bg.any())
        for field_name in ('opacities', 'scales', 'rotations'):
            self.assertTrue(calls[0][1][field_name].requires_grad)
            self.assertFalse(calls[1][1][field_name].requires_grad)
        output['semantic'][0].mean().backward()
        self.assertGreater(net.local_motion.boundary[-1].weight.grad.abs().sum(), 0.)

    def test_semantic_only_without_valid_join(self):
        opt = options()
        views, field = make_scene(opt)
        for cam in views:
            cam.original_depth = (1 + cam.structure).permute(1, 2, 0)
        masks = TrainingMasks(views, opt)
        state = build_partition(field, masks, opt)
        self.assertNotIn('reference', state)
        self.assertFalse(state['confidence'].any())
        self.assertTrue((state['probability'] > .5).any())
        edge = masks.target(views[0])[2] == 0
        self.assertFalse(masks.target(views[0])[1][edge].any())
        self.assertTrue(state['known'][edge.flatten()].any())

    def test_checkpoint_and_render_state(self):
        opt = options()
        views, field = make_scene(opt)
        model = GaussianModel(0, opt)
        model._deformation = field._deformation
        model._xyz = torch.nn.Parameter(field.get_xyz, requires_grad=False)
        model._deformation_table = field._deformation_table
        model.local_state = build_partition(field, TrainingMasks(views, opt), opt)
        model.training_setup(opt)
        head = model._deformation.deformation_net.local_motion.pose[-1]
        head.bias.sum().backward()
        model.optimizer.step()
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'checkpoint.pth'
            torch.save(model.capture(), checkpoint)
            resumed = GaussianModel(0, opt)
            resumed.restore(torch.load(checkpoint), opt)
            restored = resumed._deformation.deformation_net.local_motion.pose[-1]
            self.assertIn(restored.bias, resumed.optimizer.state)
            self.assertFalse(resumed.get_xyz.requires_grad)
            torch.testing.assert_close(restored.bias, head.bias)
            torch.testing.assert_close(resumed.local_state['triples'], model.local_state['triples'])
            resumed.save_deformation(folder)

            opt.use_local_deformation = False
            inference = GaussianModel(0, opt)
            inference._xyz = field.get_xyz
            inference.load_model(folder)
            self.assertTrue(hasattr(inference._deformation.deformation_net, 'local_motion'))
            torch.testing.assert_close(inference.local_state['reference'], model.local_state['reference'])
            torch.testing.assert_close(inference._deformation_table, field._deformation_table)
            inference._xyz = field.get_xyz.flip(0)
            with self.assertRaisesRegex(ValueError, 'do not match'):
                inference.load_model(folder)

    def test_warmup_partition_and_shared_gradients(self):
        opt = options()
        cams, model = make_scene(opt)
        masks = TrainingMasks(cams, opt)
        state = build_partition(model, masks, opt)
        self.assertGreater(len(state['triples']), 0)
        self.assertEqual(state['ref_time'], .4)
        self.assertFalse(state['reference'].requires_grad)
        net = model._deformation
        idx = model._deformation_table
        xyz = model.get_xyz
        args = (xyz[idx], model._scaling[idx], model._rotation[idx], model._opacity[idx],
                torch.full_like(model._opacity[idx], .6))
        self.assertEqual(len(net(*args)), 4)
        inner = net.deformation_net
        with patch.object(inner, 'query_time', wraps=inner.query_time) as query:
            output = net(*args, local=(state, idx))
            self.assertEqual(query.call_count, 1)
        full = xyz.clone()
        full[idx] = output[0]
        torch.testing.assert_close(full, xyz, atol=1e-5, rtol=1e-5)
        terms = geometry_losses(full, state, output[-1], opt)
        self.assertTrue(all(v.item() < 1e-6 for v in terms.values()))
        (full[:, 0].mean() + sum(terms.values())).backward()
        heads = inner.local_motion
        for head in (heads.pose, heads.core, heads.boundary, inner.pos_deform):
            grad = head[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            self.assertTrue(any(p is head[-1].weight for p in net.get_mlp_parameters()))

    def test_missing_masks_and_disabled_path(self):
        opt = options()
        opt.use_local_deformation = False
        cams, model = make_scene(opt)
        self.assertFalse(hasattr(model._deformation.deformation_net, "local_motion"))
        for cam in cams:
            cam.structure = None
        cams[0].structure = torch.zeros(1, 48, 48)
        masks = TrainingMasks(cams, opt)
        self.assertIsNone(masks.target(cams[0]))
        self.assertEqual(build_partition(model, masks, opt), {})

    def test_depth_and_occlusion(self):
        cams, _ = make_scene(options())
        xyz = torch.tensor([[0., 0., .5], [0., 0., 1.], [2., 0., .5]])
        ids, _ = visible_centers(xyz, cams[0], torch.ones(3), .05)
        self.assertEqual(ids.tolist(), [0])
        mask = np.zeros((24, 24), dtype=np.float32)
        mask[:, :12] = 1.
        depth = 1 + mask
        _, edge, join = boundary_maps(mask, depth > 0, depth, np.ones_like(depth), .1)
        self.assertFalse(edge.any() or join.any())

    def test_time_block_cap_and_unknown(self):
        opt = options()
        samples = [torch.tensor([[v, 0], [1., 0], [v - .5, 0], [1., 0]])
                   for v in (0., 0., 0., 1., 1.)]
        p, known, s, c = fuse_observations(samples, torch.tensor([0, 0, 0, 1, 2]), opt, 'cpu')
        self.assertAlmostEqual(p[0].item(), 2/3, places=5)
        self.assertEqual(s[0], .5)
        self.assertEqual(known.tolist(), [1., 0.])
        self.assertEqual(c[1], 0.)

    def test_stretch_and_extremes(self):
        ref = torch.tensor([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]])
        state = dict(reference=ref, triples=torch.tensor([[0, 1, 2]]),
                     band_edges=torch.tensor([[0, 1], [1, 2]]),
                     triple_weight=torch.ones(1), core_edges=torch.empty(0, 2))
        def costs(a, b):
            xyz = ref.clone()
            xyz[1:, 0] = torch.tensor([a, a+b])
            return geometry_losses(xyz, state, dict(core_res=0., band_res=0.), options())
        self.assertEqual(costs(12, 12)['jump'], 0.)
        self.assertAlmostEqual(costs(10, 14)['jump'].item(), .0566, places=4)
        self.assertGreater(costs(20, 20)['stretch'], 0.)
        self.assertGreater(costs(5, 5)['stretch'], 0.)

    def test_rigid_fit_and_gates(self):
        a, b = band_weights(torch.tensor([-.2, 0., .2]), .2)
        self.assertEqual(a.tolist(), [0., .5, 1.])
        self.assertEqual(b.tolist(), [0., 1., 0.])
        xyz = torch.randn(20, 3)
        r = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pose = fit_pose(xyz, xyz @ r.T + 1, torch.zeros(3), torch.ones(20))
        torch.testing.assert_close(rotation_matrix(pose[:6]), r)
        torch.testing.assert_close(pose[6:], torch.ones(3))

    def test_semantic_loss(self):
        target = torch.tensor([[[1., 0., 1.]], [[1., 1., 0.]], [[0., -10., 2.]]])
        channels = torch.tensor([[[.3, .4, .1]], [[1., 1., 1.]], [[1., 1., 1.]]], requires_grad=True)
        losses = mask_losses(channels, target, options())
        sum(losses.values()).backward()
        self.assertLess(channels.grad[0, 0, 0], 0)
        self.assertGreater(channels.grad[0, 0, 1], 0)
        self.assertEqual(channels.grad[0, 0, 2], 0)
        self.assertEqual(sum(mask_losses(torch.zeros_like(channels), target, options()).values()), 0.)


if __name__ == "__main__":
    unittest.main()
