---
license: mit
library_name: pytorch
tags:
- world-model
- robotics
- policy-evaluation
- fetchpush
- mujoco
---

# Qrius Eval Ensemble

Five small world models that judge whether a simulated robot-arm trial will succeed, and decline the trials they are
unsure about. Each model has 553,497 parameters and runs on a CPU.

## Result

24 policies that produced none of the models' training data, 200 new tasks each, 14,400 trials. Half the trials knock
the block 8 cm sideways partway through. "Right" means the verdict matches the MuJoCo simulator.

| Judge | Right on the 70% of trials it judges |
| --- | --- |
| **These five models, voting** | **93.2%** (95% CI 92.3 to 93.9) |
| One of them alone (average of five) | 87.9% |
| [Eval Lite](https://github.com/QriusLabs/eval-lite), our first model | 83.2% |
| Oracle told each policy's true success rate | 79.6% |

- Judging every trial without declining any: 84% right.
- Rank correlation between predicted and true success rates: 0.975 across the 24 policies.
- Running only the declined 30% in the simulator gives success rates within 1.2 points on average.

## Use

```python
import numpy as np
from qrius_eval import EnsembleJudge, BCPolicy
from qrius_eval.fetchpush import make_env
from qrius_eval.judge import THRESHOLD_70

judge = EnsembleJudge.load("weights")
bc = BCPolicy.load("weights/bc_n2000_s1.pt")
policy = lambda obs, goal_xy, t: np.stack([bc(o, g) for o, g in zip(obs, goal_xy)])

o, _ = make_env().reset(seed=0)
verdict, confidence, distances = judge(policy, o["observation"][None], o["desired_goal"][None])
print("success" if verdict[0] else "failure", "- trust it" if confidence[0] >= THRESHOLD_70 else "- unsure, run it for real")
```

## Reproduce

Python 3.12 or 3.13, CPU only. It took 9 minutes with 2 worker processes on a 2-core Linux machine.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python reproduce.py --workers 2
```

The published numbers come from an Apple-silicon Mac. A rerun on x86 Linux gave 93.18% against 93.16%: small
floating-point differences change a few individual trials.

## How it works

Each model is a plain network (three hidden layers of 512) that predicts the next 25-number FetchPush state from the
current state and action. The policy acts inside each model for 50 steps. A model votes "success" if the block ends
within 5 cm of the goal. Confidence is the size of the average log-distance margin minus the spread between models.

All five were trained on the same 2,000 simulated episodes with different random seeds: a quarter random actions, the
rest from learned and scripted pushers, most with added action noise. Failures were kept.

## Limits

- **Simulation only, one task, exact object positions as input.** It has not been shown to work on a real robot.
- Strong test policies are scripted pushers related to those in the training data, plus a learned copy of one.
- Judged calls of "success" are right less often than calls of "failure" (86% on the 18 original policies).
- Success rates for policies with added action noise come out about 5 points too high.
- Do not use them to pick the best policy for each task. Their picks among 18 noise-free policies succeeded 79.0% of the
  time, against 84.3% for always using the strongest policy (a follow-up on the same data).
- Do not use the models to plan or train a policy and then judge that policy with them. In an earlier test, policies
  that planned with the evaluating model scored 20 to 66 points too high.

## Files

`weights/world_model_41..45.pt` are the five models. The other weights are the learned test policies.
`expected/results.json` holds the published numbers for each policy.

MIT licence. Built by [Qrius Labs](https://qriuslabs.com), gm@qriuslabs.com.
