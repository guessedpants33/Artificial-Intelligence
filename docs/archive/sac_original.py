import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['MPLBACKEND'] = 'Agg'

import collections
import random
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import rldurham as rld
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

USERNAME = 'djsh68'
DEVICE = torch.device('cpu')


def mlp(in_dim: int, hidden_dims: list[int], out_dim: int) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def put(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.tensor(np.asarray(s), dtype=torch.float32, device=DEVICE),
            torch.tensor(np.asarray(a), dtype=torch.float32, device=DEVICE),
            torch.tensor(np.asarray(r), dtype=torch.float32, device=DEVICE).unsqueeze(1),
            torch.tensor(np.asarray(s2), dtype=torch.float32, device=DEVICE),
            torch.tensor(np.asarray(d), dtype=torch.float32, device=DEVICE).unsqueeze(1),
        )

    def size(self) -> int:
        return len(self.buffer)


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, action_low, action_high, hidden_dims=(256, 256), lr=3e-4):
        super().__init__()
        self.net = mlp(obs_dim, list(hidden_dims), 2 * act_dim)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        action_low = torch.tensor(action_low, dtype=torch.float32, device=DEVICE)
        action_high = torch.tensor(action_high, dtype=torch.float32, device=DEVICE)
        self.register_buffer('action_scale', (action_high - action_low) / 2.0)
        self.register_buffer('action_bias', (action_high + action_low) / 2.0)
        self.log_std_min = -5.0
        self.log_std_max = 2.0

    def forward(self, obs):
        out = self.net(obs)
        mean, log_std = torch.chunk(out, 2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        z = dist.rsample()
        y = torch.tanh(z)
        action = y * self.action_scale + self.action_bias

        log_prob = dist.log_prob(z)
        log_prob -= torch.log(1 - y.pow(2) + 1e-6)
        log_prob -= torch.log(self.action_scale.abs() + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean_action


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims=(256, 256), lr=3e-4):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, list(hidden_dims), 1)
        self.q2 = mlp(obs_dim + act_dim, list(hidden_dims), 1)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class Temperature:
    def __init__(self, init_alpha: float, lr: float, target_entropy: float):
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=DEVICE, requires_grad=True)
        self.optimizer = optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = target_entropy

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def update(self, log_prob):
        loss = -(self.alpha * (log_prob + self.target_entropy).detach()).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 300_000
    warmup_steps: int = 5_000
    update_after: int = 2_000
    policy_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 0.2
    reward_scale: float = 0.1
    hidden_dims: tuple[int, int] = (256, 256)


class SACAgent:
    def __init__(self, env, cfg: SACConfig):
        self.env = env
        self.cfg = cfg
        _, _, act_dim, obs_dim = rld.env_info(env, print_out=True)

        self.replay = ReplayBuffer(cfg.buffer_size)
        self.actor = GaussianPolicy(
            obs_dim,
            act_dim,
            env.action_space.low,
            env.action_space.high,
            hidden_dims=cfg.hidden_dims,
            lr=cfg.policy_lr,
        ).to(DEVICE)
        self.critic = TwinQCritic(obs_dim, act_dim, hidden_dims=cfg.hidden_dims, lr=cfg.critic_lr).to(DEVICE)
        self.critic_target = TwinQCritic(obs_dim, act_dim, hidden_dims=cfg.hidden_dims, lr=cfg.critic_lr).to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.temp = Temperature(cfg.init_alpha, cfg.alpha_lr, target_entropy=-float(act_dim))

        self.total_steps = 0

    def act(self, state, evaluate=False):
        state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            if evaluate:
                _, _, action = self.actor.sample(state_t)
            else:
                action, _, _ = self.actor.sample(state_t)
        return action.squeeze(0).cpu().numpy()

    def put(self, s, a, r, s2, done):
        self.replay.put((s, a, r * self.cfg.reward_scale, s2, float(done)))

    def soft_update(self):
        with torch.no_grad():
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(1.0 - self.cfg.tau)
                p_targ.data.add_(self.cfg.tau * p.data)

    def update(self):
        s, a, r, s2, d = self.replay.sample(self.cfg.batch_size)

        with torch.no_grad():
            next_a, next_logp, _ = self.actor.sample(s2)
            q1_t, q2_t = self.critic_target(s2, next_a)
            min_q_t = torch.min(q1_t, q2_t)
            target = r + (1.0 - d) * self.cfg.gamma * (min_q_t - self.temp.alpha.detach() * next_logp)

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic.optimizer.zero_grad()
        critic_loss.backward()
        self.critic.optimizer.step()

        new_a, logp, _ = self.actor.sample(s)
        q1_pi, q2_pi = self.critic(s, new_a)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.temp.alpha.detach() * logp - min_q_pi).mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        self.temp.update(logp)
        self.soft_update()

    def episode(self):
        state, _ = self.env.reset()
        done = False
        info = {}

        while not done:
            if self.total_steps < self.cfg.warmup_steps:
                action = self.env.action_space.sample()
            else:
                action = self.act(state, evaluate=False)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            self.put(state, action, reward, next_state, done)
            state = next_state
            self.total_steps += 1

            if self.replay.size() >= self.cfg.batch_size and self.total_steps >= self.cfg.update_after:
                self.update()

        return info


def run(hardcore: bool = False, episodes: int = 1000, video_every: int = 50, seed: int = 42) -> None:
    env = rld.make('rldurham/Walker', render_mode='rgb_array', hardcore=hardcore)
    rld.seed_everything(seed, env)

    env = rld.Recorder(
        env,
        smoothing=10,
        video=True,
        video_folder='videos',
        video_prefix=f'{USERNAME}-agent-video',
        logs=True,
    )
    recorder = env
    recorder.video = False

    tracker = rld.InfoTracker()
    env = rld.transparent_wrapper(gym.wrappers.ClipReward)(env, min_reward=-10)

    agent = SACAgent(env, SACConfig())

    for n_epi in range(episodes):
        recorder.video = ((n_epi + 1) % video_every == 0)
        info = agent.episode()
        env.add_stats(info, ignore_existing=True)
        tracker.track(info)

        if (n_epi + 1) % 25 == 0:
            print(f'episode={n_epi+1:4d}  total_steps={agent.total_steps:7d}  last_return={info.get("r", np.nan):8.2f}')

    tracker.plot(r_mean_=True, r_std_=True, r_sum=dict(linestyle=':', marker='x'))
    plt.savefig(f'{USERNAME}-sac-convergence.png', dpi=200, bbox_inches='tight')
    plt.close()

    env.close()
    env.write_log(folder='logs', file=f'{USERNAME}-agent-log.txt')


if __name__ == '__main__':
    run(hardcore=False, episodes=1000, video_every=50, seed=42)
