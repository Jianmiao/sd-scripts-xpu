﻿& "C:\lora训练炉\venv\Scripts\Activate.ps1";
$env:PYTHONIOENCODING='utf-8';
$env:PYTHONUTF8='1';
$env:TOKENIZERS_PARALLELISM='false';
$env:CUDA_VISIBLE_DEVICES='1';$env:ZE_AFFINITY_MASK='1';
python -u -m accelerate.commands.launch --num_cpu_threads_per_process 1 --mixed_precision bf16 "C:\lora训练炉\sdxl_train_network.py" --config_file="C:\lora训练炉\training-ui\jobs\夜哀乐\_merged_config.toml"
