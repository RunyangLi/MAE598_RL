"""Shared component Transformer, normalization, and clipped PPO.

Architecture follows the released HERD controller (commit 9fbdf8c): separate
actor/critic, learned position embeddings, intra-component attention followed
by averaged component tokens and inter-component attention. Gaussian commands
have fixed std=.2, one sample per active actuator component. Decoder
conditioning and value pooling follow the reference implementation. The
simulator adapter, rather than the policy, adds the actuator rest length 1.
"""
from __future__ import annotations

import copy
import hashlib
import math
import numpy as np
import torch
from torch import nn


class RunningMoments:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        count = len(values)
        if not count:
            return
        delta = values.mean(axis=0) - self.mean
        total = self.count + count
        second = self.var * self.count + values.var(axis=0) * count + delta**2 * self.count * count / total
        self.mean += delta * count / total
        self.var = second / total
        self.count = total

    def state(self):
        return dict(mean=self.mean.copy(), var=self.var.copy(), count=self.count)

    def load(self, state):
        self.mean = np.asarray(state["mean"]).copy()
        self.var = np.asarray(state["var"]).copy()
        self.count = float(state["count"])


class Normalizer:
    def __init__(self, global_dim: int, gamma=.99):
        self.cells = RunningMoments((25, 23))
        self.global_obs = RunningMoments((global_dim,))
        self.returns = RunningMoments(())
        self.gamma = gamma
        self.discounted = None

    def observations(self, observation, update=True):
        result = {key: np.asarray(value).copy() for key, value in observation.items()}
        for key, rms in (("cells", self.cells), ("global", self.global_obs)):
            if update:
                rms.update(result[key])
            result[key] = np.clip((result[key] - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)
        return result

    def reset_returns(self, n_envs):
        self.discounted = np.zeros(n_envs, dtype=np.float64)

    def rewards(self, reward, done):
        reward = np.asarray(reward, dtype=np.float64)
        self.discounted = self.gamma * self.discounted + reward
        self.returns.update(self.discounted)
        normalized = np.clip(reward / np.sqrt(self.returns.var + 1e-8), -10, 10).astype(np.float32)
        self.discounted[np.asarray(done, dtype=bool)] = 0
        return normalized

    def state(self):
        return {"cells": self.cells.state(), "global_obs": self.global_obs.state(),
                "returns": self.returns.state(), "gamma": self.gamma}

    def load(self, state):
        for key in ("cells", "global_obs", "returns"):
            getattr(self, key).load(state[key])
        self.gamma = state["gamma"]


def stack_observations(observations):
    return {key: np.stack([o[key] for o in observations]) for key in observations[0]}


def to_torch(observation, device):
    return {key: torch.as_tensor(value, device=device) for key, value in observation.items()}


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(64), nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 1, dropout=0., batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x, mask=None, padding=None):
        normalized = self.norm1(x)
        attended = self.attention(normalized, normalized, normalized, attn_mask=mask,
                                  key_padding_mask=padding, need_weights=False)[0]
        x = x + attended
        return x + self.feedforward(self.norm2(x))


class ComponentNetwork(nn.Module):
    def __init__(self, global_dim: int, actor: bool):
        super().__init__()
        self.projection = nn.Linear(23, 64)
        self.position = nn.Parameter(torch.randn(1, 25, 64))
        block = AttentionBlock()
        self.local = block
        self.global_attention = copy.deepcopy(block)
        self.decoder = nn.Sequential(nn.Linear(64 + global_dim + 23, 64),
                                     nn.Tanh() if actor else nn.ReLU(), nn.Linear(64, 1))
        nn.init.uniform_(self.projection.weight, -.1, .1)
        nn.init.uniform_(self.decoder[-1].weight, -.1, .1)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, obs):
        cells = obs["cells"].float()
        groups = obs["groups"].long()
        same_component_mask = groups[:, :, None] != groups[:, None, :]
        x = self.projection(cells) * math.sqrt(64) + self.position
        x = self.local(x, mask=same_component_mask)
        x = obs["group_matrix"].float() @ x
        x = self.global_attention(x, padding=~obs["group_occupied"].bool())
        global_obs = obs["global"].float()[:, None, :].expand(-1, 25, -1)
        # Reference condition_decoder concatenates the original cell features.
        return self.decoder(torch.cat((x, global_obs, cells), dim=-1)).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(self, global_dim: int, action_std=.2):
        super().__init__()
        self.global_dim, self.action_std = global_dim, action_std
        self.critic = ComponentNetwork(global_dim, actor=False)
        self.actor = ComponentNetwork(global_dim, actor=True)

    def value(self, obs):
        group_values = self.critic(obs)
        occupied = obs["occupied"].float()
        # Match the released reference's value-pooling convention; it is not
        # silently replaced with a different critic for the ablation.
        return (group_values * occupied).sum(-1) / occupied.sum(-1).clamp_min(1)

    def deterministic_actions(self, obs):
        return torch.tanh(self.actor(obs))

    def forward(self, obs, actions=None, deterministic=False):
        value = self.value(obs)
        mean = self.deterministic_actions(obs)
        # Bounded means and a positive fixed std are valid by construction.
        # Revalidating distribution parameters here would synchronize CUDA at
        # every environment step; loss/action finiteness is checked elsewhere.
        distribution = torch.distributions.Normal(mean, torch.full_like(mean, self.action_std), validate_args=False)
        if actions is None:
            actions = mean if deterministic else distribution.sample()
        mask = obs["group_actuator"].float()
        log_probability = (distribution.log_prob(actions) * mask).sum(-1)
        # Fixed std means the entropy term has no learnable std parameter.
        entropy = (distribution.entropy() * mask).sum(-1)
        return value, actions, log_probability, entropy

    def fingerprint(self):
        digest = hashlib.sha256()
        for name, parameter in sorted(self.state_dict().items()):
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()


def generalized_advantage(reward, values, next_values, dones, gamma=.99, lam=.95):
    """Per-design rollouts never bootstrap across a morphology replacement."""
    advantage = torch.zeros_like(reward)
    running = torch.zeros_like(reward[0])
    for time in reversed(range(len(reward))):
        continuation = 1.0 - dones[time].float()
        residual = reward[time] + gamma * next_values[time] * continuation - values[time]
        running = residual + gamma * lam * continuation * running
        advantage[time] = running
    return advantage, advantage + values


def ppo_update(model, optimizer, observation, actions, old_log_probability, old_value,
               advantage, returns, epochs=8, minibatches=8, clip=.1):
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    count = len(actions)
    losses = []
    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(count, device=actions.device)
        for index in torch.tensor_split(permutation, min(minibatches, count)):
            mini_obs = {key: value[index] for key, value in observation.items()}
            value, _, log_probability, entropy = model(mini_obs, actions=actions[index])
            ratio = torch.exp(log_probability - old_log_probability[index])
            policy_loss = -torch.minimum(ratio * advantage[index],
                                         ratio.clamp(1-clip, 1+clip) * advantage[index]).mean()
            clipped_value = old_value[index] + (value-old_value[index]).clamp(-clip, clip)
            value_loss = .5 * torch.maximum((value-returns[index])**2,
                                            (clipped_value-returns[index])**2).mean()
            loss = policy_loss + .5 * value_loss - .01 * entropy.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("PPO loss is nonfinite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            losses.append((float(policy_loss.detach()), float(value_loss.detach()), float(grad_norm)))
    return dict(zip(("policy_loss", "value_loss", "gradient_norm"), np.mean(losses, axis=0).tolist()))
