# -*- coding: utf-8 -*-
"""Generic operator correctness gate for the evolution loop (verification layer).

Tolerance convention from _test_fa2.py:42: fp32 1e-4 / fp16 2e-2 / bf16 3e-2 (max abs err).
PASS if max_abs_err <= atol; relative error is printed for manual review.

Usage in a kernel test file:

    from check_op import CheckReport
    rep = CheckReport("fused_rope")
    rep.check("fwd", got, ref)
    rep.check("grads", (dq, dk), (ref_dq, ref_dk))
    sys.exit(0 if rep.summary() == 0 else 1)
"""

import sys

import torch

TOL = {torch.float32: 1e-4, torch.float16: 2e-2, torch.bfloat16: 3e-2}


class CheckReport:
    """Accumulates PASS/FAIL lines; summary() returns the number of failures."""

    def __init__(self, label=""):
        self.label = label
        self.n_pass = 0
        self.n_fail = 0

    def check(self, name, got, ref, atol=None):
        if isinstance(got, (tuple, list)):
            assert isinstance(ref, (tuple, list)) and len(got) == len(ref)
            for i, (g, r) in enumerate(zip(got, ref)):
                self._one(f"{name}[{i}]", g, r, atol)
        else:
            self._one(name, got, ref, atol)

    def _one(self, name, got, ref, atol=None):
        dt = got.dtype
        g = got.detach().float()
        r = ref.detach().float()
        max_abs = (g - r).abs().max().item()
        denom = r.abs().max().item()
        rel = max_abs / (denom if denom > 0 else 1.0)
        if atol is None:
            atol = TOL.get(dt, 1e-2)
        ok = max_abs <= atol
        tag = "PASS" if ok else "FAIL"
        print(f"{tag} {self.label}:{name} dtype={dt} max_abs={max_abs:.3e} rel={rel:.3e} atol={atol}")
        sys.stdout.flush()
        if ok:
            self.n_pass += 1
        else:
            self.n_fail += 1

    def summary(self):
        if self.n_fail == 0:
            print(f"ALL PASS ({self.n_pass} checks)")
        else:
            print(f"{self.n_fail} FAILED ({self.n_pass} passed)")
        sys.stdout.flush()
        return self.n_fail
