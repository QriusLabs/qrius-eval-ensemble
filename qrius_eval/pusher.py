"""The scripted pusher used for five of the 24 test policies."""
import numpy as np


class ScriptedPusher:
    """Closed-loop pusher: travel raised to a point behind the block on the line to the target, descend, push.

    Fingers stay closed. All quantities from the 25-d observation: grip pos obs[0:3], block pos obs[3:6].
    """

    def __init__(self, behind: float = 0.055, z_off: float = 0.0, z_high: float = 0.08, at_tol: float = 0.012,
                 keep_tol: float = 0.025, gain: float = 10.0, lat_gain: float = 2.0, reach: float = 0.05):
        self.behind, self.z_off, self.z_high, self.at_tol, self.keep_tol = behind, z_off, z_high, at_tol, keep_tol
        self.gain, self.lat_gain, self.reach = gain, lat_gain, reach

    def __call__(self, obs: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
        p, b = obs[0:3], obs[3:6]
        v = target_xy - b[:2]
        dist = np.linalg.norm(v)
        a = np.zeros(4)
        a[3] = -1.0
        if dist < 0.01:
            return a
        d = v / dist
        rel = p[:2] - b[:2]
        lon = rel @ d                                  # along the push line (negative = behind the block)
        lat = rel - lon * d                            # sideways offset from the line
        z_push, z_up = b[2] + self.z_off, b[2] + self.z_high
        low = abs(p[2] - z_push) < 0.015
        s = b[:2] - d * self.behind
        if low and -self.behind - 0.03 < lon < -0.02 and np.linalg.norm(lat) < self.keep_tol:
            tgt_xy = b[:2] + d * min(dist, self.reach) - d * self.behind - self.lat_gain * lat      # push
            tgt = np.array([tgt_xy[0], tgt_xy[1], z_push])
        elif np.linalg.norm(p[:2] - s) < self.at_tol:
            tgt = np.array([s[0], s[1], z_push])                                                 # descend
        elif p[2] < z_up - 0.02 and np.linalg.norm(rel) < 0.09:
            tgt = np.array([p[0], p[1], z_up])                                                   # rise first
        else:
            tgt = np.array([s[0], s[1], z_up])                                                   # travel raised
        a[:3] = np.clip(self.gain * (tgt - p), -1.0, 1.0)
        return a
