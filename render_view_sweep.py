import os
import numpy as np
import torch
import imageio
from tqdm import tqdm
from argparse import ArgumentParser

from scene import Scene
from scene.cameras import MiniCam
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams
from utils.general_utils import safe_state
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def build_perturbed_camera(base_cam, yaw_deg=0.0, pitch_deg=0.0):
    """Create a camera with small yaw and pitch perturbation around the original camera."""
    R = base_cam.R.detach().cpu().numpy().astype(np.float32)
    T = base_cam.T.detach().cpu().numpy().astype(np.float32)

    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)

    cy, sy = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)

    Ry = np.array([
        [cy, 0.0, sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0, cy]
    ], dtype=np.float32)

    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cx, -sx],
        [0.0, sx, cx]
    ], dtype=np.float32)

    # Apply local camera-frame perturbation.
    R_new = R @ Ry @ Rx
    T_new = T.copy()

    dev = base_cam.R.device
    world_view_transform = torch.tensor(
        getWorld2View2(R_new, T_new, np.zeros(3), 1.0),
        dtype=torch.float32,
        device=dev,
    ).transpose(0, 1)

    projection_matrix = getProjectionMatrix(
        znear=base_cam.znear,
        zfar=base_cam.zfar,
        fovX=base_cam.FoVx,
        fovY=base_cam.FoVy,
    ).transpose(0, 1)

    full_proj_transform = (
        world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))
    ).squeeze(0)

    return MiniCam(
        width=base_cam.image_width,
        height=base_cam.image_height,
        fovy=base_cam.FoVy,
        fovx=base_cam.FoVx,
        znear=base_cam.znear,
        zfar=base_cam.zfar,
        world_view_transform=world_view_transform,
        full_proj_transform=full_proj_transform,
        time=base_cam.time,
    )


def render_view_sweep(model_path, iteration, scene, gaussians, pipeline, background, yaw_amp_deg=6.0, pitch_amp_deg=4.0, fps=30.0, save_frames=True):
    views = scene.getVideoCameras()
    if len(views) == 0:
        raise ValueError("No video cameras found in this scene.")

    render_frames = []
    output_dir = os.path.join(model_path, "view_sweep")
    frame_dir = os.path.join(output_dir, f"ours_{iteration}", "renders")
    if save_frames:
        os.makedirs(frame_dir, exist_ok=True)

    n = len(views)
    for idx, view in enumerate(tqdm(views, desc="Perturbed camera rendering")):
        # Sweep from -amp to +amp smoothly.
        t = 0.0 if n == 1 else (idx / (n - 1))
        yaw_deg = yaw_amp_deg * (2.0 * t - 1.0)
        pitch_deg = pitch_amp_deg * (1.0 - 2.0 * abs(t - 0.5))

        perturbed_view = build_perturbed_camera(view, yaw_deg=yaw_deg, pitch_deg=pitch_deg)
        rendering = render(perturbed_view, gaussians, pipeline, background, stage='fine')
        img = rendering["render"].clamp(0.0, 1.0).detach().cpu()
        render_frames.append(img)

        if save_frames:
            out_path = os.path.join(frame_dir, f"{idx:05d}.png")
            torchvision_save = __import__("torchvision").utils.save_image
            torchvision_save(img, out_path)

    arr = torch.stack(render_frames, dim=0).permute(0, 2, 3, 1)
    arr = (arr * 255.0).clamp(0, 255).cpu().numpy().astype(np.uint8)
    video_path = os.path.join(output_dir, f"ours_{iteration}_yaw_pitch_sweep.mp4")
    imageio.mimwrite(video_path, arr, fps=fps, quality=8)
    print(f"Saved perturbed-view video to: {video_path}")
    if save_frames:
        print(f"Saved frame images to: {frame_dir}")

    return video_path


def main():
    import psutil

    psutil.Process().cpu_affinity(list(range(psutil.cpu_count()))[:1])

    parser = ArgumentParser(description="Render a small yaw + pitch camera sweep around the reconstructed scene.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--configs", type=str)
    parser.add_argument("--yaw_amp_deg", type=float, default=6.0)
    parser.add_argument("--pitch_amp_deg", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--no_save_frames", action="store_true")

    args = get_combined_args(parser)

    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)

    safe_state(args.quiet)

    with torch.no_grad():
        gaussians = GaussianModel(args.sh_degree, hyperparam.extract(args))
        scene = Scene(model.extract(args), gaussians, load_iteration=args.iteration, shuffle=False, load_coarse=model.extract(args).no_fine)

        bg_color = [1, 1, 1] if model.extract(args).white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        render_view_sweep(
            model_path=args.model_path,
            iteration=scene.loaded_iter,
            scene=scene,
            gaussians=gaussians,
            pipeline=pipeline.extract(args),
            background=background,
            yaw_amp_deg=args.yaw_amp_deg,
            pitch_amp_deg=args.pitch_amp_deg,
            fps=args.fps,
            save_frames=not args.no_save_frames,
        )


if __name__ == "__main__":
    main()
