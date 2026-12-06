"""带 NaN 守门的 SDXL LoRA 训练入口。

与 sdxl_train_network.py 的唯一区别：启动前给 AdamW.step 装上 nan_guard，
其余参数、模型、数据集、存档逻辑完全一致。

用法：
  python sdxl_train_guard.py --config_file=training-ui/jobs/墨中梦/_merged_config_mzm_v2.toml
"""

import nan_guard

nan_guard.install()

import sdxl_train_network as app  # noqa: E402
from library import train_util  # noqa: E402

if __name__ == "__main__":
    parser = app.setup_parser()
    args = parser.parse_args()
    train_util.verify_command_line_training_args(args)
    args = train_util.read_config_from_file(args, parser)

    trainer = app.SdxlNetworkTrainer()
    trainer.train(args)
