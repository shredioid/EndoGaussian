# python train.py -s <scene> --expname local_s0 --configs arguments/endonerf/local_s0.py
# python render.py --model_path output/local_s0 --configs arguments/endonerf/local_s0.py
_base_ = './pulling_mono.py'

ModelHiddenParams = dict(use_local_deformation=True)
OptimizationParams = dict(
    # First 600 of the inherited 3000 fine steps: original motion field only.
    switch_step=600,
    structure_rigidity_weight=0.0,
)
