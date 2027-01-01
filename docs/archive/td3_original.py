# -*- coding: utf-8 -*-
"""
COMP3667 Reinforcement Learning Coursework
Final hardcore-environment agent: TD3 on rldurham/Walker (hardcore=True)

Submission filename to use: djsh68-agent-code-hardcore.py
Username: djsh68
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only
os.environ["MPLBACKEND"] = "Agg"         # no popup windows

import collections
import random
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import rldurham as rld

USERNAME = "djsh68"
DEVICE = torch.device("cpu")


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
    return nn.Sequential(*layers)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros((size, 1), dtype=np.float32)
        self.done_buf = np.zeros((size, 1), dtype=np.float32)
        self.max_size = size
        self.ptr = 0
        self.size = 0

    def put(self, obs, act, rew, next_obs, done):
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = dict(
            obs=torch.tensor(self.obs_buf[idxs], dtype=torch.float32, device=DEVICE),
            act=torch.tensor(self.act_buf[idxs], dtype=torch.float32, device=DEVICE),
            rew=torch.tensor(self.rew_buf[idxs], dtype=torch.float32, device=DEVICE),
            next_obs=torch.tensor(self.next_obs_buf[idxs], dtype=torch.float32, device=DEVICE),
            done=torch.tensor(self.done_buf[idxs], dtype=torch.float32, device=DEVICE),
        )
        return batch


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes, action_low, action_high):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes), nn.ReLU, nn.ReLU)
        self.out = nn.Linear(hidden_sizes[-1], act_dim)

        action_low = torch.tensor(action_low, dtype=torch.float32)
        action_high = torch.tensor(action_high, dtype=torch.float32)
        self.register_buffer("action_low", action_low)
        self.register_buffer("action_high", action_high)
        self.register_buffer("action_scale", (action_high - action_low) / 2.0)
        self.register_buffer("action_bias", (action_high + action_low) / 2.0)

    def forward(self, obs):
        h = self.net(obs)
        raw = torch.tanh(self.out(h))
        return raw * self.action_scale + self.action_bias


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__()
        self.q = mlp([obs_dim + act_dim] + list(hidden_sizes) + [1], nn.ReLU, nn.Identity)

    def forward(self, obs, act):
        return self.q(torch.cat([obs, act], dim=-1))


@dataclass
class TD3Config:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    hidden_sizes: tuple = (256, 256)
    buffer_size: int = 750_000
    batch_size: int = 256
    start_steps: int = 15_000
    update_after: int = 4_000
    updates_per_step: int = 1
    policy_delay: int = 2
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise_start: float = 0.30
    exploration_noise_end: float = 0.05
    exploration_decay_steps: int = 2_000_000
    reward_scale: float = 0.1


class TD3Agent:
    def __init__(self, env, cfg: TD3Config):
        self.env = env
        self.cfg = cfg

        obs_dim = int(np.prod(env.observation_space.shape))
        act_dim = int(np.prod(env.action_space.shape))
        action_low = env.action_space.low
        action_high = env.action_space.high

        self.actor = DeterministicActor(obs_dim, act_dim, cfg.hidden_sizes, action_low, action_high).to(DEVICE)
        self.actor_target = DeterministicActor(obs_dim, act_dim, cfg.hidden_sizes, action_low, action_high).to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.q1 = Critic(obs_dim, act_dim, cfg.hidden_sizes).to(DEVICE)
        self.q2 = Critic(obs_dim, act_dim, cfg.hidden_sizes).to(DEVICE)
        self.q1_target = Critic(obs_dim, act_dim, cfg.hidden_sizes).to(DEVICE)
        self.q2_target = Critic(obs_dim, act_dim, cfg.hidden_sizes).to(DEVICE)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.q1_optimizer = optim.Adam(self.q1.parameters(), lr=cfg.critic_lr)
        self.q2_optimizer = optim.Adam(self.q2.parameters(), lr=cfg.critic_lr)

        self.replay = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size)
        self.total_steps = 0
        self.update_steps = 0
        self.action_low = torch.tensor(action_low, dtype=torch.float32, device=DEVICE)
        self.action_high = torch.tensor(action_high, dtype=torch.float32, device=DEVICE)

    def current_exploration_std(self):
        frac = min(1.0, self.total_steps / float(self.cfg.exploration_decay_steps))
        return self.cfg.exploration_noise_start + frac * (self.cfg.exploration_noise_end - self.cfg.exploration_noise_start)

    def action(self, obs, training=True):
        if training and self.total_steps < self.cfg.start_steps:
            return self.env.action_space.sample().astype(np.float32)

        obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(obs_t).cpu().numpy()[0]

        if training:
            noise = np.random.normal(0.0, self.current_exploration_std(), size=action.shape)
            action = action + noise
            action = np.clip(action, self.env.action_space.low, self.env.action_space.high)

        return action.astype(np.float32)

    def put(self, obs, act, rew, next_obs, done):
        self.replay.put(obs, act, self.cfg.reward_scale * rew, next_obs, float(done))

    def soft_update(self, source, target):
        with torch.no_grad():
            for p, p_targ in zip(source.parameters(), target.parameters()):
                p_targ.data.mul_(1.0 - self.cfg.tau)
                p_targ.data.add_(self.cfg.tau * p.data)

    def update(self):
        if self.replay.size < max(self.cfg.batch_size, self.cfg.update_after):
            return

        for _ in range(self.cfg.updates_per_step):
            self.update_steps += 1
            batch = self.replay.sample(self.cfg.batch_size)
            obs, act = batch["obs"], batch["act"]
            rew, next_obs, done = batch["rew"], batch["next_obs"], batch["done"]

            with torch.no_grad():
                noise = torch.randn_like(act) * self.cfg.policy_noise
                noise = torch.clamp(noise, -self.cfg.noise_clip, self.cfg.noise_clip)
                next_action = self.actor_target(next_obs) + noise
                next_action = torch.max(torch.min(next_action, self.action_high), self.action_low)

                q1_target = self.q1_target(next_obs, next_action)
                q2_target = self.q2_target(next_obs, next_action)
                q_target_min = torch.min(q1_target, q2_target)
                backup = rew + self.cfg.gamma * (1.0 - done) * q_target_min

            q1_loss = F.mse_loss(self.q1(obs, act), backup)
            q2_loss = F.mse_loss(self.q2(obs, act), backup)

            self.q1_optimizer.zero_grad()
            q1_loss.backward()
            self.q1_optimizer.step()

            self.q2_optimizer.zero_grad()
            q2_loss.backward()
            self.q2_optimizer.step()

            if self.update_steps % self.cfg.policy_delay == 0:
                actor_loss = -self.q1(obs, self.actor(obs)).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                self.soft_update(self.actor, self.actor_target)
                self.soft_update(self.q1, self.q1_target)
                self.soft_update(self.q2, self.q2_target)

    def episode(self):
        obs, _ = self.env.reset()
        done = False
        info = {}
        while not done:
            act = self.action(obs, training=True)
            next_obs, rew, terminated, truncated, info = self.env.step(act)
            done = terminated or truncated
            self.put(obs, act, rew, next_obs, done)
            obs = next_obs
            self.total_steps += 1
            self.update()
        return info


def run(hardcore=True, episodes=2000, video_every=50, seed=42):
    env = rld.make("rldurham/Walker", render_mode="rgb_array", hardcore=hardcore)
    rld.seed_everything(seed, env)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = rld.Recorder(
        env,
        smoothing=10,
        video=True,
        video_folder="videos",
        video_prefix=f"{USERNAME}-agent-video-hardcore",
        logs=True,
    )
    recorder = env
    recorder.video = False

    tracker = rld.InfoTracker()
    env = rld.transparent_wrapper(gym.wrappers.ClipReward)(env, min_reward=-10)

    discrete_act, discrete_obs, act_dim, obs_dim = rld.env_info(env, print_out=True)
    agent = TD3Agent(env, TD3Config())

    recent_scores = collections.deque(maxlen=20)
    for n_epi in range(episodes):
        recorder.video = ((n_epi + 1) % video_every == 0)
        info = agent.episode()
        env.add_stats(info, ignore_existing=True)
        tracker.track(info)

        score = None
        for key in ("r", "return", "episode_reward", "r_sum", "score"):
            if key in info:
                score = info[key]
                break
        if score is not None:
            recent_scores.append(float(score))

        if (n_epi + 1) % 10 == 0:
            mean20 = np.mean(recent_scores) if recent_scores else float("nan")
            noise_std = agent.current_exploration_std()
            print(
                f"Episode {n_epi + 1:4d}/{episodes} | steps={agent.total_steps:8d} | "
                f"mean20={mean20:8.2f} | noise={noise_std:.3f}"
            )

    tracker.plot(r_mean_=True, r_std_=True, r_sum=dict(linestyle=":", marker="x"))
    plt.savefig(f"{USERNAME}-convergence-hardcore.png", dpi=200, bbox_inches="tight")
    plt.close()

    env.close()
    env.write_log(folder="logs", file=f"{USERNAME}-agent-log-hardcore.txt")


if __name__ == "__main__":
    run(hardcore=True, episodes=2000, video_every=50, seed=42)
