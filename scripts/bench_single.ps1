param([string]$Tag = "run")

$root = 'C:\lora训练炉'
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
$env:ZE_AFFINITY_MASK = '1'
$env:XPU_DP = '0'
$cfg = 'C:\lora训练炉\training-ui\jobs\banai1145_dp_smoke\config.toml'
$out = 'C:\lora训练炉\.collab\tmp\bench_single.txt'

$variants = @(
    @{ n = 'base_w2';      a = @() },
    @{ n = 'w6_persist';   a = @('--max_data_loader_n_workers', '6', '--persistent_data_loader_workers') },
    @{ n = 'fp16_w6';      a = @('--max_data_loader_n_workers', '6', '--persistent_data_loader_workers', '--mixed_precision', 'fp16') },
    @{ n = 'w8_persist';   a = @('--max_data_loader_n_workers', '8', '--persistent_data_loader_workers') }
)

foreach ($v in $variants) {
    $dir = Join-Path $root ".collab\tmp\bs_$($v.n)"
    $args = @('sdxl_train_network.py', '--config_file', $cfg, '--max_train_steps', '16',
        '--logging_dir', (Join-Path $dir 'logs'), '--output_dir', (Join-Path $dir 'out'),
        '--output_name', $v.n) + $v.a
    $res = & '.\venv\Scripts\python.exe' @args 2>&1 | Select-String -Pattern 's/it' | Select-Object -Last 1
    "$Tag $($v.n): $($res.Line)" | Add-Content $out
}
"BENCH_DONE" | Add-Content $out
