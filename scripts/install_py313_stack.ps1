# Install the training stack into the relocatable Python 3.13.
# No venv on purpose: this tree is meant to be zipped and shipped, and a venv
# hardcodes its base interpreter path in pyvenv.cfg, which breaks on relocation.

$ErrorActionPreference = 'Stop'
$PY   = 'C:\lora训练炉\python313\python.exe'
$WHEEL = 'C:\lora训练炉\.collab\tmp\wheels\torch-2.15.0+xpu-cp313-cp313-win_amd64.whl'
$XPU  = 'https://download.pytorch.org/whl/xpu'
$PYPI = 'https://pypi.org/simple'

Write-Host "=== 1/3 torch 2.15.0+xpu (local wheel) ==="
& $PY -m pip install --no-cache-dir $WHEEL
if ($LASTEXITCODE -ne 0) { throw "torch install failed: $LASTEXITCODE" }

Write-Host "=== 2/3 torchvision 0.29.1+xpu ==="
& $PY -m pip install --no-cache-dir --index-url $XPU 'torchvision==0.29.1+xpu'
if ($LASTEXITCODE -ne 0) { throw "torchvision install failed: $LASTEXITCODE" }

Write-Host "=== 3/3 training deps ==="
# safetensors is pinned to a newer release: 0.4.5 ships no cp313 win wheel and
# would need a Rust toolchain to build from source.
& $PY -m pip install --no-cache-dir --index-url $PYPI `
    'accelerate==1.6.0' `
    'diffusers==0.32.1' `
    'transformers==4.54.1' `
    'safetensors>=0.4.5' `
    'huggingface-hub==0.34.3' `
    'numpy>=2.0' `
    'einops==0.7.0' `
    'ftfy==6.3.1' `
    'pillow' `
    'opencv-python' `
    'toml==0.10.2' `
    'voluptuous==0.15.2' `
    'imagesize==1.4.1' `
    'rich==14.1.0' `
    'sentencepiece' `
    'tqdm' `
    'regex' `
    'protobuf'
if ($LASTEXITCODE -ne 0) { throw "deps install failed: $LASTEXITCODE" }

Write-Host "=== verify ==="
& $PY -c @"
import torch, sys
print('python', sys.version.split()[0])
print('torch ', torch.__version__)
print('xpu   ', torch.xpu.is_available(), torch.xpu.device_count())
p = torch.xpu.get_device_properties(0)
print('device', p.name, '| driver', p.driver_version)
cap = torch.xpu.get_device_capability(0)
for k in ('has_bfloat16_conversions','has_bfloat16_arithmetic','has_subgroup_matrix_multiply_accumulate'):
    print(f'  {k} = {cap.get(k)}')
a = torch.randn(2048, 2048, device='xpu', dtype=torch.bfloat16)
print('bf16 matmul ok:', bool((a @ a).abs().sum() > 0))
"@
