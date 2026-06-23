import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'environment'))

# 确保 LiteGS 自带的 fused_ssim 优先于 pip 版本
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'litegs', 'submodules', 'fused_ssim'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'litegs', 'submodules', 'fused_ssim', 'build', 'lib.linux-x86_64-cpython-310'))

from argparse import ArgumentParser
import torch

import litegs
import litegs.config

if __name__ == "__main__":
    parser = ArgumentParser(description="LiteGS Training Script")
    lp_cdo, op_cdo, pp_cdo, dp_cdo = litegs.config.get_default_arg()

    # 设置 LiteGS 训练参数 (100,000 次迭代 ≈ 392 epochs)
    lp_cdo.source_path = "../360_v2/bonsai"
    lp_cdo.model_path = "./output"
    lp_cdo.images = "images"
    lp_cdo.eval = True
    op_cdo.iterations = 100000
    op_cdo.position_lr_max_steps = 100000
    op_cdo.position_lr_final = 0.0000016
    pp_cdo.cluster_size = 0
    dp_cdo.target_primitives = 3000000

    litegs.arguments.ModelParams.add_cmdline_arg(lp_cdo, parser)
    litegs.arguments.OptimizationParams.add_cmdline_arg(op_cdo, parser)
    litegs.arguments.PipelineParams.add_cmdline_arg(pp_cdo, parser)
    litegs.arguments.DensifyParams.add_cmdline_arg(dp_cdo, parser)

    # test_epochs: 每~10% 测试一次，绘制 PSNR 曲线
    parser.add_argument("--test_epochs", nargs="+", type=int, default=[40, 80, 120, 160, 200, 240, 280, 320, 360, 391])
    parser.add_argument("--save_epochs", nargs="+", type=int, default=[100, 200, 300])
    parser.add_argument("--checkpoint_epochs", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])

    lp = litegs.arguments.ModelParams.extract(args)
    op = litegs.arguments.OptimizationParams.extract(args)
    pp = litegs.arguments.PipelineParams.extract(args)
    dp = litegs.arguments.DensifyParams.extract(args)

    litegs.training.start(lp, op, pp, dp,
                          args.test_epochs, args.save_epochs,
                          args.checkpoint_epochs, args.start_checkpoint)