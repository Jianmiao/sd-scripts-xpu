# Anima LoRA resume launcher (continue from mzm_anima-000001-state, step 236) — 统一绑卡1
$env:ZE_AFFINITY_MASK = '1'
$env:ANIMA_XPU_ATTN_CHUNK = '1024'
$env:ANIMA_XPU_ATTN_GC = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TOKENIZERS_PARALLELISM = 'false'

$job = 'C:\lora训练炉\training-ui\jobs\墨中梦Anima'
$ts = Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'
$log = "$job\logs\train_${ts}_mzmanima"
$state = "$job\output\mzm_anima-000001-state"

$p = Start-Process -FilePath 'C:\lora训练炉\venv\Scripts\python.exe' `
    -ArgumentList '-u', 'anima_train_network.py', "--config_file=$job\config_anima.toml", "--resume=$state" `
    -WorkingDirectory 'C:\lora训练炉' `
    -RedirectStandardOutput "$log.log" `
    -RedirectStandardError "$log.err.log" `
    -WindowStyle Hidden -PassThru

Set-Content -LiteralPath 'C:\lora训练炉\.collab\tmp\mzmanima.pid' -Value $p.Id -Encoding utf8
Set-Content -LiteralPath 'C:\lora训练炉\.collab\tmp\mzmanima.logpath' -Value "$log.err.log" -Encoding utf8
Write-Host "started pid=$($p.Id) log=$log.err.log"
