# 墨中梦 Anima 训练启动器（带实测最优参数）
# 2026-12-02 实测：1536 分辨率下 ANIMA_XPU_ATTN_CHUNK 从默认 512 提到 1024，
# 单步 148s -> 58~75s（约 2.2 倍），显存 15.3GB 不增反降；2048 反而退化到 ~90s。
# 用法：powershell -File start_mzmanima.ps1

$env:ZE_AFFINITY_MASK = '1'          # 绑卡1（统一只用卡1）
$env:ANIMA_XPU_ATTN_CHUNK = '1024'   # 关键提速项
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TOKENIZERS_PARALLELISM = 'false'

$job = 'C:\lora训练炉\training-ui\jobs\墨中梦Anima'
$ts = Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'
$log = "$job\logs\train_${ts}_mzmanima"

$p = Start-Process -FilePath 'C:\lora训练炉\venv\Scripts\python.exe' `
    -ArgumentList '-u', 'anima_train_network.py', "--config_file=$job\config_anima.toml" `
    -WorkingDirectory 'C:\lora训练炉' `
    -RedirectStandardOutput "$log.log" `
    -RedirectStandardError "$log.err.log" `
    -WindowStyle Hidden -PassThru

Set-Content -LiteralPath 'C:\lora训练炉\.collab\tmp\mzmanima.pid' -Value $p.Id -Encoding utf8
Set-Content -LiteralPath 'C:\lora训练炉\.collab\tmp\mzmanima.logpath' -Value "$log.err.log" -Encoding utf8
Write-Host "started pid=$($p.Id) log=$log.err.log"
