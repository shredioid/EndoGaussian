# 由 scripts/deepAndColmap/make_configs.py 生成（场景：seq_3）
# 单目深度（monodepth/，Depth-Anything-V2）模式；改完请重跑训练
ModelParams = dict(
    extra_mark = 'endonerf',
    mode = 'monocular',
    camera_extent = 10          # endonerf 分支实际使用 getNerfppNorm(相机中心) 的 radius
)

OptimizationParams = dict(
    coarse_iterations = 2000,

    deformation_lr_init = 0.00016,
    deformation_lr_final = 0.0000016,
    deformation_lr_delay_mult = 0.01,
    grid_lr_init = 0.0016,
    grid_lr_final = 0.000016,
    iterations = 30000,
    percent_dense = 0.01,

    # --- 点数增长控制 ---
    # 上一轮实测：阈值 0.001/0.0015 + opacity 0.012 时点数从 200k 只涨到 206k（≈没长），
    # 显存只用 3.9GB/12GB。这轮放开阈值，并用 max_points 兜住显存。
    max_points = 450000,                 # 新增：高斯点数上限（显存保险，超上限只剪枝不新增）
    densify_from_iter = 500,
    densify_until_iter = 10000,
    densification_interval = 100,
    densify_grad_threshold_coarse = 0.0006,     # 官方 0.0002 / 上轮 0.0010
    densify_grad_threshold_fine_init = 0.0006,
    densify_grad_threshold_after = 0.0008,
    opacity_threshold_coarse = 0.005,           # 官方 0.005 / 上轮 0.012
    opacity_threshold_fine_init = 0.005,
    opacity_threshold_fine_after = 0.005,
    pruning_from_iter = 500,
    pruning_interval = 100,              # 注意：配置里的 prune_interval 是死参数，这个才生效
    opacity_reset_interval = 8000,

    position_lr_max_steps = 20000,
    lambda_dssim = 0.2,
    lambda_lpips = 0.05                  # train.py 已改为半分辨率计算 LPIPS
)

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 64,        # 32 → 64：hexplane 每点特征翻倍（细节/动态能力）
     'resolution': [64, 64, 64, 240]

    },
    multires = [1, 2, 4, 8],               # [1,2,4] → 恢复最高频一层
    defor_depth = 0,
    net_width = 64,                        # 32 → 64：变形 MLP 更宽
    timenet_width = 64,
    timenet_output = 32,
    plane_tv_weight = 0,
    time_smoothness_weight = 0,
    l1_time_planes =  0,
    weight_decay_iteration=0,
)
