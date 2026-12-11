"""Idempotently gate Triton-Intel's remove-layout-conversions pass behind
TRITON_INTEL_SKIP_RLC=1.

Why: on Arc A770 (Xe-HPG) every `tl.dot` kernel aborts inside that MLIR pass
(LLVM assert / PassManager::run failed), which kills the process and cannot be
caught by the kernel tuner. Skipping the pass lets those kernels compile; the
resulting code still matches the PyTorch reference to bf16 rounding.

Usage:  python patch_triton_intel_rlc.py [path\to\triton\backends\intel\compiler.py]
"""
import sys
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\lora训练炉\venv_moss\Lib\site-packages\triton\backends\intel\compiler.py")
text = path.read_text(encoding="utf-8")
old = "        intel.passes.ttgpuir.add_remove_layout_conversions(pm)"
new = ('        if not os.environ.get("TRITON_INTEL_SKIP_RLC"):\n'
       "            intel.passes.ttgpuir.add_remove_layout_conversions(pm)")
if new in text:
    print(f"already patched: {path}")
elif old in text:
    text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"patched {text.count(new)} call sites: {path}")
else:
    print(f"pattern not found, nothing changed: {path}")
    sys.exit(1)
