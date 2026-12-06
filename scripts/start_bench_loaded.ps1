# Card0 loaded baseline bench launcher (10 steps, banai on card1)
$env:ZE_AFFINITY_MASK = '0'
$env:ANIMA_XPU_ATTN_CHUNK = '1024'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TOKENIZERS_PARALLELISM = 'false'

$root = 'C:\lora训练炉\.collab\tmp\bench_loaded'
New-Item -ItemType Directory -Force -Path "$root\logs", "$root\out" | Out-Null
$ts = Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'
$log = "$root\logs\bench_${ts}"

$p = Start-Process -FilePath 'C:\lora训练炉\venv\Scripts\python.exe' `
    -ArgumentList '-u', 'anima_train_network.py', "--config_file=$root\bench_loaded_config.toml" `
    -WorkingDirectory 'C:\lora训练炉' `
    -RedirectStandardOutput "$log.log" `
    -RedirectStandardError "$log.err.log" `
    -WindowStyle Hidden -PassThru

Set-Content -LiteralPath "$root\bench.pid" -Value $p.Id -Encoding utf8
Set-Content -LiteralPath "$root\bench.logpath" -Value "$log.err.log" -Encoding utf8
Set-Content -LiteralPath "$root\bench.start.txt" -Value (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') -Encoding utf8
Write-Host "started pid=$($p.Id) log=$log.err.log"
