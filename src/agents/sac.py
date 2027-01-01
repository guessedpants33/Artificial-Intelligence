"""Original SAC agent, adapted for standard Gymnasium environments."""
import collections
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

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
        act_dim = int(np.prod(env.action_space.shape))
        obs_dim = int(np.prod(env.observation_space.shape))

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
        self.update_steps = 0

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
        self.update_steps += 1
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

