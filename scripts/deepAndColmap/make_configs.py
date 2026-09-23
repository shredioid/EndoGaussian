#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为每个场景生成训练配置 arguments/endonerf/<scene>.py（单目模式）。

生成内容 = 官方 arguments/endonerf/pulling.py 的模板 + mode='monocular'
（endonerf 分支下 camera_extent 会被 getNerfppNorm 用相机中心重算，填 10 只是占位）。

用法：
    python scripts/deepAndColmap/make_configs.py --scene data/endonerf/seq_1
    python scripts/deepAndColmap/make_configs.py --scene data/endonerf/seq_1 --iterations 30000

随后训练：
    python train.py -s data/endonerf/seq_1 --port 6017 --expname endonerf/seq_1 \
        --configs arguments/endonerf/seq_1.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

TEMPLATE = """# 由 scripts/deepAndColmap/make_configs.py 生成（场景：{scene}）
# 单目深度（monodepth/，Depth-Anything-V2）模式；改完请重跑训练
ModelParams = dict(
    extra_mark = 'endonerf',
    mode = 'monocular',
    camera_extent = 10          # endonerf 分支实际使用 getNerfppNorm(相机中心) 的 radius
)

OptimizationParams = dict(
    coarse_iterations = 1000,
    deformation_lr_init = 0.00016,
    deformation_lr_final = 0.0000016,
    deformation_lr_delay_mult = 0.01,
    grid_lr_init = 0.0016,
    grid_lr_final = 0.000016,
    iterations = {iterations},
    percent_dense = 0.01,
    opacity_reset_interval = 4000,
    position_lr_max_steps = 4000,
    prune_interval = 3000
)

ModelHiddenParams = dict(
    kplanes_config = {{
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 64,
     'resolution': [64, 64, 64, 100]

    }},
    multires = [1, 2, 4, 8],
    defor_depth = 0,
    net_width = 32,
    plane_tv_weight = 0,
    time_smoothness_weight = 0,
    l1_time_planes =  0,
    weight_decay_iteration=0,
)
"""


def parse_args():
    p = argparse.ArgumentParser(description="生成 endonerf 单目训练配置")
    p.add_argument("--scene", nargs="+", required=True, help="场景目录")
    p.add_argument("--out-dir", default=os.path.join(C.REPO_ROOT, "arguments", "endonerf"))
    p.add_argument("--iterations", type=int, default=3000, help="训练迭代数（默认与官方 pulling 一致）")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for scene in args.scene:
        scene_name = os.path.basename(scene.rstrip("/"))
        out = os.path.join(args.out_dir, "{}.py".format(scene_name))
        if os.path.exists(out) and not args.overwrite:
            C.warn("已存在，跳过（--overwrite 覆盖）：{}".format(C.rel(out)))
            continue
        with open(out, "w") as f:
            f.write(TEMPLATE.format(scene=scene_name, iterations=args.iterations))
        C.log("写入 {}".format(C.rel(out)))
        C.log("  训练命令：python train.py -s {} --port 6017 --expname endonerf/{} "
              "--configs arguments/endonerf/{}.py".format(
                  C.rel(scene).rstrip("/"), scene_name, scene_name))


if __name__ == "__main__":
    main()
