"""DeltaProduct as a YAIB model, with a chosen number of Householder factors in each layer.

Copied into YAIB by work/yaib/install.sh together with work/boxes_lib.py, whose pure-PyTorch layer (the one used on Boxes
and MIMIC) it reuses unchanged. orders=(2, 1) means two factors in the first layer and one in the second; (1, 1) is
DeltaNet with eigenvalues in [-1, 1]. Like YAIB's own models it reads the hourly grid and returns a prediction per hour.
"""
import gin
from torch import nn

from icu_benchmarks.constants import RunMode
from icu_benchmarks.models.dl_models.boxes_lib import Block, RMSNorm
from icu_benchmarks.models.wrappers import DLPredictionWrapper


@gin.configurable
class DeltaProductNet(DLPredictionWrapper):
    _supported_run_modes = [RunMode.classification, RunMode.regression]

    def __init__(self, input_size, hidden, num_classes, *args, orders=(2, 1), heads=4, ff_mult=2, dropout=0.0, **kwargs):
        orders = tuple(int(k) for k in str(orders).strip("()[] ").replace("-", ",").split(",") if k.strip())
        if not orders or min(orders) < 1:
            raise ValueError(f"orders must hold at least one factor per layer, got {orders}")
        if hidden % heads:
            raise ValueError(f"hidden ({hidden}) must be a multiple of heads ({heads})")
        super().__init__(*args, input_size=input_size, hidden=hidden, num_classes=num_classes, orders=str(orders),
                         heads=heads, ff_mult=ff_mult, dropout=dropout, **kwargs)
        self.embed, self.drop = nn.Linear(input_size[2], hidden), nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(hidden, heads, hidden // heads, "delta", None, k, ff_mult * hidden, 32, 4, True) for k in orders)
        self.norm, self.logit = RMSNorm(hidden), nn.Linear(hidden, num_classes)

    def forward(self, x):
        h = self.drop(self.embed(x))
        for b in self.blocks:
            h = h + self.drop(b(h) - h)
        return self.logit(self.norm(h))
