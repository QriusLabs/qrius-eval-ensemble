"""The two network types used here: the evaluation world model and the goal-conditioned BC policies it scores.

WorldModel: MLP on (standardized 25-d FetchPush observation, 4-d action) -> 512 -> 512 -> 512 -> standardized
next-observation delta. Trained only on its own data (see README), never used for planning or for training a policy.
BCPolicy: MLP on (standardized observation 25 + goal xy 2) -> 512 -> 512 -> 4, output clipped to [-1, 1].
Weights are plain state_dicts (torch.load(..., weights_only=True))."""
import numpy as np
import torch
from torch import nn


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(29, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 25))
        for name in ("o_mu", "o_sd", "d_mu", "d_sd"):
            self.register_buffer(name, torch.zeros(25) if "mu" in name else torch.ones(25))

    @classmethod
    def load(cls, path):
        m = cls(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return m.eval()

    @torch.no_grad()
    def step(self, o, a):
        """o: (N, 25) observation, a: (N, 4) action -> predicted next observation (N, 25)."""
        x = torch.cat([(o - self.o_mu) / self.o_sd, a], -1)
        return o + self.net(x) * self.d_sd + self.d_mu


class _BCNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(27, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 4))
        self.register_buffer("mu", torch.zeros(27))
        self.register_buffer("sd", torch.ones(27))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


class BCPolicy:
    def __init__(self, net):
        self.net = net.eval()

    @classmethod
    def load(cls, path):
        n = _BCNet(); n.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return cls(n)

    @torch.no_grad()
    def __call__(self, obs, goal_xy):
        x = torch.as_tensor(np.concatenate([obs, goal_xy]), dtype=torch.float32)[None]
        return self.net(x)[0].clamp(-1, 1).numpy()
