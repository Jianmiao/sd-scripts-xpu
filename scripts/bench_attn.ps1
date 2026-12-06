$root = 'C:\lora训练炉'
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
$env:ZE_AFFINITY_MASK = '1'
$env:XPU_DP = '0'
$cfg = 'C:\lora训练炉\training-ui\jobs\banai1145_dp_smoke\config.toml'
$out = 'C:\lora训练炉\.collab\tmp\bench_attn.txt'

$variants = @(
    @{ n = 'chunk512';  e = @{ ANIMA_XPU_ATTN_CHUNK = '512' };  a = @() },
    @{ n = 'chunk2048'; e = @{ ANIMA_XPU_ATTN_CHUNK = '2048' }; a = @() },
    @{ n = 'chunk4096'; e = @{ ANIMA_XPU_ATTN_CHUNK = '4096' }; a = @() },
    @{ n = 'gc1_1024';  e = @{ ANIMA_XPU_ATTN_GC = '1' };       a = @() },
    @{ n = 'w1';        e = @{};                                a = @('--max_data_loader_n_workers', '1') }
)

foreach ($v in $variants) {
    $env:ANIMA_XPU_ATTN_CHUNK = ''
    $env:ANIMA_XPU_ATTN_GC = ''
    foreach ($k in $v.e.Keys) { Set-Item -Path "Env:$k" -Value $v.e[$k] }

    $dir = Join-Path $root ".collab\tmp\ba_$($v.n)"
    $cli = @('sdxl_train_network.py', '--config_file', $cfg, '--max_train_steps', '12',
        '--logging_dir', (Join-Path $dir 'logs'), '--output_dir', (Join-Path $dir 'out'),
        '--output_name', $v.n) + $v.a
    $res = & '.\venv\Scripts\python.exe' @cli 2>&1 | Select-String -Pattern 's/it|Error|错误' | Select-Object -Last 1
    "$($v.n): $($res.Line)" | Add-Content $out
}
"BENCH2_DONE" | Add-Content $out
