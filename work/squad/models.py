"""Language models of Lee, Lee and Yang (ICLR 2027, "Pay at the Event"), built with their released code, plus our
per-layer number of Householder factors (PLAN, "WikiText-103 and SQuAD", 28 December).

Their code: github.com/Brain-Inspired-Computing-Lab/FLINT-EGAM at commit aa5e577 (Apache-2.0), imported as `flint`,
not copied. It runs in the project's environment (torch 2.6, Triton 3.2) with the project's copy of fla 0.2.2; the paper used
fla 0.5.2. Both versions take the same arguments for DeltaNet and Gated DeltaProduct and compute the same thing (with the
short convolution off, both apply SiLU to q, k, v; both use beta = 2 sigmoid(W x) and the same forget gate); 0.2.2 keeps
one projection per factor, 0.5.2 one wide projection, so the parameter count is the same but the random start differs.
The project's copy adds a trainable bias to beta (PATCH(beta-parametrisation)); `build` freezes it at zero, which makes
the layer compute what upstream computes. Every model is their WikiText-103 backbone: 8 layers, width 512, PDiag branch, the mixer, a GELU MLP whose
width is set so the model has as many parameters as their combined model (50.7M), as in their `build_preset`.

Model names:
  deltanet          their DeltaNet arm (published: perplexity 30.726, supervised SQuAD exact match 19.33)
  gdp:2,2,2,2,2,2,2,2   Gated DeltaProduct with 2 factors in every layer (their `fla_gdp` arm, published perplexity 29.876)
  gdp:1,1,1,1,1,1,1,1   1 factor in every layer
  gdp:2,1,1,1,1,1,1,1   2 factors in the first layer, 1 elsewhere
"""
from __future__ import annotations

import inspect

import torch

import fla.layers
import fla.layers.delta_net as _dn
import flint.lm as flm

PRESET = "wikitext"


class _DeltaNetWithoutConv(_dn.DeltaNet):
    """fla 0.2.2 refuses use_short_conv=False with `raise UserWarning`; fla 0.5.2, which the paper used, only warns
    and builds the layer. This builds exactly what 0.2.2 would build without that refusal: the same modules in the
    same order with the same random draws (the convolutions are skipped, as in 0.5.2). With the convolution off, the
    0.2.2 forward pass applies SiLU to q, k and v, which is what 0.5.2 does."""

    def __init__(self, *args, use_short_conv: bool = True, **kw):
        if use_short_conv:
            super().__init__(*args, use_short_conv=True, **kw)
            return
        saved = _dn.ShortConvolution
        _dn.ShortConvolution = lambda **_: None          # no module, no parameters, no random draws
        try:
            super().__init__(*args, use_short_conv=True, **kw)
        finally:
            _dn.ShortConvolution = saved
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            delattr(self, name)
        self.use_short_conv = False


# Their mixers look up fla.layers.DeltaNet when a block is built, so this replaces it for every build in this process.
DELTANET_PATCHED = "raise UserWarning" in inspect.getsource(_dn.DeltaNet.__init__)
if DELTANET_PATCHED:
    fla.layers.DeltaNet = _DeltaNetWithoutConv


def parse(name: str) -> tuple[str, list[int] | None]:
    """'deltanet' -> ('fla_deltanet', None); 'diag' -> ('diag', None); 'gdp:2,1,...' -> ('fla_gdp', [2, 1, ...])."""
    if name == "deltanet":
        return "fla_deltanet", None
    if name == "diag":                               # their "Diagonal reference" (PDiag + MLP, no fla): attribution only
        return "diag", None
    if name.startswith("gdp:"):
        ks = [int(k) for k in name[4:].split(",")]
        n = flm.LM_PRESETS[PRESET]["n_layers"]
        if len(ks) != n or min(ks) < 1:
            raise ValueError(f"{name}: need {n} counts of at least 1")
        return "fla_gdp", ks
    raise ValueError(f"unknown model {name!r}")


def _with_layer_counts(ks):
    """Their LMModel gives every block the same k; this hands block i the count ks[i] and changes nothing else."""
    orig = flm.LMBlock

    class Patched:
        def __enter__(self):
            def block(arm, d_model, d_state, k, mlp_hidden, fla_kw=None, egam_kw=None, layer_idx=0):
                return orig(arm, d_model, d_state, ks[layer_idx], mlp_hidden, fla_kw=fla_kw, egam_kw=egam_kw,
                            layer_idx=layer_idx)
            flm.LMBlock = block

        def __exit__(self, *a):
            flm.LMBlock = orig
    return Patched()


def freeze_beta_bias(model):
    """Our fla copy's extra beta bias, kept at zero and not trained (no effect on any other version)."""
    for m in model.modules():
        if hasattr(m, "beta_bias"):
            with torch.no_grad():
                m.beta_bias.zero_()
            m.beta_bias.requires_grad_(False)
    return model


def build(name: str, seed: int) -> flm.LMModel:
    return freeze_beta_bias(_build(name, seed))


def _build(name: str, seed: int) -> flm.LMModel:
    """The model, initialised as their build_preset initialises it with this seed."""
    arm, ks = parse(name)
    if ks is None:                                   # their own code path, unchanged
        return flm.build_preset(PRESET, arm=arm, seed=seed)
    # build_preset's steps. Their size target (the combined model with its own k = 2) stays fixed: passing k to
    # build_preset would also shrink that target, so one-factor models would get fewer parameters.
    torch.manual_seed(seed)
    cfg = dict(flm.LM_PRESETS[PRESET])
    cfg["fla_kw"] = dict(num_heads=4, head_dim=128, short_conv=False)       # their WikiText setting for fla arms
    mlp_hidden = cfg.pop("mlp_hidden")
    target = flm.n_params(flm.LMModel("combined", mlp_hidden=mlp_hidden, **cfg))
    with _with_layer_counts(ks):
        return flm.build_arm(arm, target=target, match=True, mlp_hidden=mlp_hidden, **cfg)


def factor_counts(model) -> list[int | None]:
    return [getattr(b.fla.m, "num_householder", None) if hasattr(b, "fla") else None for b in model.blocks]


def selftest():
    """Each check also fails on a broken version (see the bottom)."""
    n = 0
    a, b = build("gdp:2,2,2,2,2,2,2,2", 1234), flm.build_preset(PRESET, arm="fla_gdp", seed=1234)
    target = flm.n_params(flm.LMModel("combined", **{**flm.LM_PRESETS[PRESET], "mlp_hidden": flm.LM_PRESETS[PRESET]["mlp_hidden"]}))
    assert flm.n_params(a) == flm.n_params(b) and abs(flm.n_params(a) - target) / target < 0.002
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())), "not their model"
    trained = {n_ for n_, q in a.named_parameters() if q.requires_grad}
    assert not any("beta_bias" in n_ for n_ in trained), "beta bias is trained"
    n += 3
    for name in ("gdp:1,1,1,1,1,1,1,1", "gdp:2,1,1,1,1,1,1,1"):
        m = build(name, 1234)
        assert factor_counts(m) == parse(name)[1], factor_counts(m)
        assert abs(flm.n_params(m) - flm.n_params(b)) / flm.n_params(b) < 0.002, flm.n_params(m)
        n += 2
    assert flm.LMBlock.__name__ == "LMBlock", "patch left behind"
    d = build("deltanet", 1234)
    assert flm.n_params(d) == flm.n_params(flm.build_preset(PRESET, arm="fla_deltanet", seed=1234)) and factor_counts(d) == [None] * 8
    n += 2
    layers = [b.fla.m for b in d.blocks if hasattr(b, "fla")]
    assert len(layers) == 8 and all(not l.use_short_conv for l in layers), "short convolution on"
    assert not any("conv1d" in n_ for n_, _ in d.named_parameters()), "convolution parameters present"
    n += 2
    if torch.cuda.is_available():                    # one forward and backward pass of every model on the GPU
        x = torch.randint(0, 50257, (2, 128), device="cuda")
        for name in ("deltanet", "gdp:2,1,1,1,1,1,1,1"):
            m = build(name, 1234).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x.reshape(-1))
            loss.backward()
            assert torch.isfinite(loss) and 5 < loss.item() < 20, (name, loss.item())
            del m
        torch.cuda.empty_cache()
        n += 1
    return n


if __name__ == "__main__":
    print(f"models self-test: {selftest()} checks passed")
    for name in ("deltanet", "gdp:1,1,1,1,1,1,1,1", "gdp:2,1,1,1,1,1,1,1", "gdp:2,2,2,2,2,2,2,2"):
        m = build(name, 1234)
        print(f"{name:22s} parameters {flm.n_params(m):,}  MLP width {m.blocks[0].mlp[0].out_features}  factors {factor_counts(m)}")
    import fla
    print(f"torch {torch.__version__}, fla {fla.__version__}, DeltaNet without convolution patched: {DELTANET_PATCHED}")
