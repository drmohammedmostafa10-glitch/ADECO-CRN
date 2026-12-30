"""The numpy inference used in simulation workers must reproduce the torch modules exactly.

Run:  python -I tests/test_online.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from adeco.rl.dqn import QNet
from adeco.sim.online import MLP, MLPPolicy, OnlineLSTM, state_dict_to_numpy
from adeco.sim.predictor import LSTMPredictor


def test_lstm(n_ch=7, T=200):
    torch.manual_seed(0)
    m = LSTMPredictor().eval()
    rng = np.random.default_rng(0)
    obs = (rng.random((T, n_ch)) < 0.5).astype(float)
    seen = rng.random((T, n_ch)) < 0.7
    x = np.stack([np.where(seen, obs, 0.5), seen], -1).transpose(1, 0, 2)
    with torch.no_grad():
        ref = torch.sigmoid(m(torch.tensor(x, dtype=torch.float32))[0]).numpy()
    on = OnlineLSTM(state_dict_to_numpy(m.state_dict()), n_ch)
    got = np.stack([on.step(obs[t], seen[t]) for t in range(T)], 1)
    err = np.abs(got - ref).max()
    assert err < 1e-5, err
    return err


def test_mlp(n=500):
    torch.manual_seed(1)
    q = QNet(13, 9).eval()
    s = np.random.default_rng(1).normal(size=(n, 13))
    with torch.no_grad():
        ref = q(torch.tensor(s, dtype=torch.float32)).numpy()
    pol = MLPPolicy(state_dict_to_numpy(q.state_dict()))
    got = pol.q(s)
    err = np.abs(got - ref).max()
    assert err < 1e-5, err
    assert all(pol.act(s[i]) == int(ref[i].argmax()) for i in range(n))
    return err


def test_fusion_dnn(n_su=20, n=300):
    """FusionDNN layout of experiments/04: Linear layers at indices 0, 3, 6 with Dropout in between."""
    import torch.nn as nn

    torch.manual_seed(2)
    net = nn.Sequential(nn.Linear(3 * n_su, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128),
                        nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
    holder = nn.Module()
    holder.net = net
    holder.eval()
    x = np.random.default_rng(2).normal(size=(n, 3 * n_su))
    with torch.no_grad():
        ref = net(torch.tensor(x, dtype=torch.float32)).numpy()[:, 0]
    got = MLP(state_dict_to_numpy(holder.state_dict()))(x)[:, 0]
    err = np.abs(got - ref).max()
    assert err < 1e-5, err
    return err


if __name__ == "__main__":
    print(f"LSTM max |diff| = {test_lstm():.2e}")
    print(f"MLP  max |diff| = {test_mlp():.2e}")
    print(f"DNN fusion max |diff| = {test_fusion_dnn():.2e}")
    print("ok")
