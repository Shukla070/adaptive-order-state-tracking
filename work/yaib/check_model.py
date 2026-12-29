"""Checks for the YAIB DeltaProduct model. Run inside YAIB's environment: uv run python <repo>/work/yaib/check_model.py
Each check must fail against a deliberately broken version."""
import sys, torch
from icu_benchmarks.models.dl_models import boxes_lib as L, deltaproduct as D
from icu_benchmarks.constants import RunMode


def net(orders, seed=0):
    torch.manual_seed(seed)
    return D.DeltaProductNet((8, 25, 10), 16, 2, orders=orders, loss=torch.nn.functional.cross_entropy,
                             optimizer=torch.optim.Adam, run_mode=RunMode.classification).eval()


def checks():
    out = {}
    x = torch.randn(3, 40, 10)
    with torch.no_grad():
        m = net("2-1")
        y = m(x)
        out["orders built per layer"] = [b.mix.delta.n_h for b in m.blocks] == [2, 1] and \
            [b.mix.delta.n_h for b in net((1, 2)).blocks] == [1, 2] and len(net("2-2").blocks) == 2
        x2 = x.clone(); x2[:, 20:] = 9.0
        out["causal: later hours do not change earlier predictions"] = torch.allclose(m(x2)[:, :20], y[:, :20], atol=1e-5)
        out["uses the past: an early change reaches the last hour"] = \
            not torch.allclose(m(torch.cat([x[:, :1] + 5, x[:, 1:]], 1))[:, -1], y[:, -1], atol=1e-4)
        q, k, v, b = torch.randn(2, 2, 70, 8), torch.randn(2, 2, 70, 3, 8), torch.randn(2, 2, 70, 3, 8), 2 * torch.rand(2, 2, 70, 3)
        k = k / k.norm(dim=-1, keepdim=True)
        out["fast layer equals the factor-by-factor reference"] = \
            torch.allclose(L.deltaproduct(q, k, v, b), L.deltaproduct_reference(q, k, v, b), atol=1e-3)
    out["one prediction per hour"] = y.shape == (3, 40, 2)
    return out


def broken(name):
    keep = (D.Block, D.DeltaProductNet.forward, L.deltaproduct)
    if name == "orders_ignored":
        D.Block = lambda d, H, dh, a, b, k, *r: keep[0](d, H, dh, a, b, 2, *r)
    if name == "looks_ahead":
        D.DeltaProductNet.forward = lambda s, x: keep[1](s, x + x.mean(1, keepdim=True))
    if name == "no_memory":
        L.deltaproduct = lambda q, k, v, b, chunk=32: v.sum(3)
    if name == "last_hour_only":
        D.DeltaProductNet.forward = lambda s, x: keep[1](s, x)[:, -1:].expand(-1, x.shape[1] - 1, -1)
    try:
        r = checks()
    except Exception:
        r = {name: False}
    D.Block, D.DeltaProductNet.forward, L.deltaproduct = keep
    return [k for k, ok in r.items() if not ok]


r = checks()
for k, ok in r.items():
    print("  ok  " if ok else "  FAIL", k)
muts = ["orders_ignored", "looks_ahead", "no_memory", "last_hour_only"]
hit = {m: broken(m) for m in muts}
for m, f in hit.items():
    print("  caught" if f else "  MISSED", m, f)
good = all(r.values()) and all(hit.values())
print("yaib model check:", "ALL PASS" if good else "FAILED", f"({len(r)} checks, {sum(map(bool, hit.values()))}/{len(muts)} broken versions caught)")
sys.exit(not good)
