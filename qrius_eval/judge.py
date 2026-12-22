"""Five world models vote on a trial and report how sure they are.

    judge = EnsembleJudge.load("weights")
    verdict, confidence, distances = judge(policy, obs0, goal)

policy(obs_batch (N, 25), goal_xy (N, 2), t) -> actions (N, 4). obs0 is the first FetchPush observation, goal the block
goal (x, y, z). The policy acts on states imagined by each model for 50 steps. verdict is True when at least 3 of the 5
models put the block within 5 cm of the goal. Keep the verdict only if confidence is high enough: THRESHOLD_70 is the
cut that judged 70% of the published test trials."""
import glob, os
import numpy as np
import torch
from .models import WorldModel

GOAL_M = 0.05
THRESHOLD_70 = 0.0371


def vote(d):
    """d: (members, N) final block-goal distances in metres -> verdict (N,), confidence (N,)."""
    margin = np.log(np.maximum(d, 0.001) / GOAL_M)
    verdict = (d < GOAL_M).sum(0) >= (len(d) // 2 + 1)
    return verdict, np.abs(margin.mean(0)) - margin.std(0, ddof=1)


@torch.no_grad()
def imagine(wm, policy, obs0, goal, steps=50, knock=None, knock_step=15):
    """Run the policy inside one world model. knock: optional (N, 2) block shift before action `knock_step`."""
    x = torch.as_tensor(np.asarray(obs0, np.float32)).clone()
    for t in range(steps):
        if knock is not None and t == knock_step:
            k = torch.as_tensor(np.asarray(knock), dtype=torch.float64)
            x = x.double(); x[:, 3:5] += k; x[:, 6:8] += k; x = x.float()
        a = np.clip(np.asarray(policy(x.numpy(), goal[:, :2], t), np.float32), -1, 1)
        x = wm.step(x, torch.as_tensor(a))
    return np.linalg.norm(x.numpy()[:, 3:6] - goal, axis=1)


class EnsembleJudge:
    def __init__(self, models):
        self.models = models

    @classmethod
    def load(cls, folder):
        paths = sorted(glob.glob(os.path.join(folder, "world_model_*.pt")))
        assert len(paths) == 5, f"expected 5 world models in {folder}, found {len(paths)}"
        return cls([WorldModel.load(p) for p in paths])

    def __call__(self, policy, obs0, goal, knock=None):
        d = np.stack([imagine(m, policy, obs0, goal, knock=knock) for m in self.models])
        verdict, confidence = vote(d)
        return verdict, confidence, d
