"""FetchPush-v4 helpers: env, the 100 test tasks (env seeds 900,000 + j), and the 8 cm knock after the 15th action."""
import numpy as np
import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)
TEST_SEED0 = 900000
KNOCK_STEP, KNOCK_M = 15, 0.08


def make_env():
    return gym.make("FetchPush-v4")


def knock_dir(task, seed0=TEST_SEED0):
    ang = np.random.default_rng([seed0 + task, 2]).uniform(0.0, 2 * np.pi)
    return np.array([np.cos(ang), np.sin(ang)])


def move_block(env, dxy):
    """Shift the block by dxy (m) in x, y; keep height and orientation; zero its velocities."""
    u = env.unwrapped
    q = u._utils.get_joint_qpos(u.model, u.data, "object0:joint").copy()
    q[:2] += np.asarray(dxy, dtype=float)
    u._utils.set_joint_qpos(u.model, u.data, "object0:joint", q)
    u._utils.set_joint_qvel(u.model, u.data, "object0:joint", np.zeros(6))
    u._mujoco.mj_forward(u.model, u.data)
