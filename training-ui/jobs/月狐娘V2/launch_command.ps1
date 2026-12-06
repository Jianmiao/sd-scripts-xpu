& "C:\lora训练炉\venv\Scripts\Activate.ps1";
$env:PYTHONIOENCODING='utf-8';
$env:PYTHONUTF8='1';
$env:TOKENIZERS_PARALLELISM='false';
$env:CUDA_VISIBLE_DEVICES='0';$env:ZE_AFFINITY_MASK='0';
$__vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat';
if (Test-Path -LiteralPath $__vcvars) {
  cmd /c "call `"$__vcvars`" >nul 2>&1 & set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path ("env:" + $matches[1]) -Value $matches[2] }
  };
  $__cl = (Get-Command cl -ErrorAction SilentlyContinue).Source;
  if ($__cl) { $env:CC = ($__cl -replace 'cl\.exe$', 'cl.EXE'); $env:CXX = $env:CC }
}
python -u -m accelerate.commands.launch --num_cpu_threads_per_process 1 --mixed_precision bf16 "C:\lora训练炉\sdxl_train_network.py" --config_file="C:\lora训练炉\training-ui\jobs\月狐娘V2\_merged_config.toml"