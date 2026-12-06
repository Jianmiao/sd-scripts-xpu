$env:ZE_AFFINITY_MASK = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:ANIMA_XPU_ATTN_GC = '1'
Set-Location 'C:\lora训练炉'

$ts = Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'
$log = "C:\lora训练炉\training-ui\jobs\墨中梦Anima\logs\train_${ts}_mzmanima.log"
$log | Set-Content 'C:\lora训练炉\.collab\tmp\mzm_anima.logpath'

& 'C:\lora训练炉\venv\Scripts\python.exe' -u anima_train_network.py --config_file 'C:\lora训练炉\training-ui\jobs\墨中梦Anima\config_anima.toml' --unsloth_offload_checkpointing --resume 'C:\lora训练炉\training-ui\jobs\墨中梦Anima\output\mzm_anima-000003-state' 1> $log 2> "$log.err"
