"""The divergence guard restores the best weights after a collapse and never acts on a healthy run."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from adeco.detectors.train import collapsed, fit


class Breaks(nn.Module):
    """Linear model whose weights are wiped at one given training step."""

    def __init__(self, at):
        super().__init__()
        self.lin, self.at, self.k = nn.Linear(4, 1), at, 0

    def forward(self, x):
        if self.training:
            self.k += 1
            if self.k == self.at:
                with torch.no_grad():
                    self.lin.weight.zero_(); self.lin.bias.fill_(8.0)
        return self.lin(x).squeeze(-1)


def run(at):
    torch.manual_seed(0)
    x = torch.randn(2000, 4)
    y = (x[:, 0] + 0.1 * torch.randn(2000) > 0).long()
    m = Breaks(at)
    h, _, _ = fit(m, x[:1500], y[:1500], x[1500:], y[1500:], epochs=12, lr=0.05, batch=50, verbose=False)
    return h


assert collapsed([0.5, 0.4, 0.6931], np.log(2)) == 2
assert collapsed([0.5, 0.4, float("nan")], np.log(2)) == 2
assert collapsed([0.69, 0.692, 0.5, 0.45], np.log(2)) is None  # a slow start is not a collapse

ok = run(at=-1)
assert sum(q["rollback"] for q in ok) == 0
broken = run(at=4 * 30)  # last step of epoch 4
first = [q["rollback"] for q in broken].index(True)
assert first == 3 and sum(q["rollback"] for q in broken) == 1
assert broken[first + 1]["val_loss"] < 1.2 * broken[first - 1]["val_loss"]
assert np.isclose(broken[first + 1]["lr"], 0.5 * broken[first]["lr"], rtol=1e-6)
print("divergence guard: ok")
