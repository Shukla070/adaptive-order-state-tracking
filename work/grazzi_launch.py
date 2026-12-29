"""Run a script of Grazzi et al.'s repository unchanged, after one compatibility shim (PLAN.md, step B amendment,
13 December 2026).

Their xLSTM package, imported by their experiments/main.py even for a DeltaNet run, calls
torch.utils.cpp_extension.include_paths(cuda=True) at import time. PyTorch 2.6 renamed that argument to
device_type="cuda". The shim maps the old argument to the new one and changes nothing else; it is only reached by
their sLSTM code's import, not by the DeltaNet computation. Their files are not edited.

    python work/grazzi_launch.py experiments/main.py --config experiments/parity_delta_net_2.yaml --seed 1
(run from their xlstm/ directory, as their readme says; tests: python work/grazzi_launch.py --selftest)
"""
import inspect
import os
import runpy
import sys

import torch.utils.cpp_extension as _ce

_orig_include_paths = _ce.include_paths


def _include_paths(*args, cuda=None, **kw):
    if cuda is not None and "device_type" not in kw:
        kw["device_type"] = "cuda" if cuda else "cpu"
    try:
        return _orig_include_paths(*args, **kw)
    except OSError:
        # No CUDA toolkit (CUDA_HOME unset). Their sLSTM import only stores a library path for compiling sLSTM kernels
        # later, which a DeltaNet run never does; fall back to the CPU include paths and say so once.
        if kw.get("device_type") != "cuda":
            raise
        print("grazzi_launch: no CUDA toolkit found; sLSTM kernels could not be compiled (not used by DeltaNet)",
              file=sys.stderr)
        kw["device_type"] = "cpu"
        return _orig_include_paths(*args, **kw)


def install():
    if "cuda" not in inspect.signature(_orig_include_paths).parameters:
        _ce.include_paths = _include_paths


def selftest():
    import tempfile
    install()
    checks = []
    try:
        try:
            want = _orig_include_paths(device_type="cuda")
        except OSError:
            want = _orig_include_paths(device_type="cpu")      # no CUDA toolkit here: the documented fallback
        checks.append(("include_paths(cuda=True) works and equals the new call (CUDA, or CPU without a toolkit)",
                       _ce.include_paths(cuda=True) == want))
    except TypeError as e:
        checks.append((f"include_paths(cuda=True) works ({e})", False))
    checks.append(("include_paths() unchanged without the old argument", _ce.include_paths() == _orig_include_paths()))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "probe.py")
        with open(p, "w") as f:
            f.write("import sys, json\nopen(sys.argv[2], 'w').write(json.dumps([sys.argv[1:], __name__]))\n")
        out = os.path.join(d, "out.json")
        saved = sys.argv
        sys.argv = ["grazzi_launch.py", p, "--seed", out]
        try:
            run(p, sys.argv[1:])
        finally:
            sys.argv = saved
        import json
        got = json.load(open(out))
        checks.append(("the launched script sees its own arguments and runs as __main__",
                       got == [["--seed", out], "__main__"]))
    for name, ok in checks:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    ok = all(g for _, g in checks)
    print(f"grazzi_launch self-test: {'ALL PASS' if ok else 'FAILURES'}")
    return ok


def run(script, argv):
    sys.argv = list(argv)
    sys.path.insert(0, os.getcwd())
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    install()
    run(sys.argv[1], sys.argv[1:])
