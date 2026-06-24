from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


EPS = 1e-6


def mlp(input_dim: int, output_dim: int, hidden_dim: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class MaskedCategoricalPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.network = mlp(obs_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.network(obs)


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.mean_net = mlp(obs_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.2))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_net(obs)
        log_std = self.log_std.clamp(-4.0, 1.0).expand_as(mean)
        std = torch.exp(log_std)
        return mean, std


@dataclass
class RunningNorm:
    size: int
    count: float = 1e-4
    mean: np.ndarray | None = None
    var: np.ndarray | None = None

    def __post_init__(self):
        if self.mean is None:
            self.mean = np.zeros((self.size,), dtype=np.float32)
        if self.var is None:
            self.var = np.ones((self.size,), dtype=np.float32)

    def update(self, observation: np.ndarray) -> None:
        obs = np.asarray(observation, dtype=np.float32)
        batch_count = 1.0
        delta = obs - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = np.zeros_like(self.var)
        m_2 = m_a + m_b + np.square(delta) * (self.count * batch_count / total_count)
        self.mean = new_mean
        self.var = np.maximum(m_2 / total_count, 1e-6)
        self.count = total_count

    def normalize(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)

    def to_payload(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "count": float(self.count),
            "mean": self.mean.tolist(),
            "var": self.var.tolist(),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], size: int) -> "RunningNorm":
        return cls(
            size=size,
            count=float(payload.get("count", 1e-4)),
            mean=np.asarray(payload.get("mean", np.zeros((size,), dtype=np.float32)), dtype=np.float32),
            var=np.asarray(payload.get("var", np.ones((size,), dtype=np.float32)), dtype=np.float32),
        )


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _ensure_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite values detected in {name}")


@dataclass
class PolicySelection:
    action: Any
    log_prob: float
    deterministic: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


class OrderingRLAgent:
    algorithm_name = "custom_reinforce_v2"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        lr: float = 1e-4,
        entropy_coef: float = 0.02,
        grad_clip_norm: float = 1.0,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.policy = MaskedCategoricalPolicy(obs_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.reward_baseline = 0.0
        self.reward_var = 1.0
        self.update_count = 0
        self.entropy_coef = float(entropy_coef)
        self.grad_clip_norm = float(grad_clip_norm)
        self.obs_norm = RunningNorm(obs_dim)

    def _normalize_obs(self, observation: np.ndarray, update_stats: bool) -> np.ndarray:
        if update_stats:
            self.obs_norm.update(observation)
        return self.obs_norm.normalize(observation)

    def select_action(self, observation: np.ndarray, action_mask: np.ndarray, deterministic: bool = False) -> PolicySelection:
        normalized_obs = self._normalize_obs(observation, update_stats=True)
        obs = torch.tensor(normalized_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.policy(obs).squeeze(0)
        _ensure_finite_tensor("ordering_logits", logits)
        mask = torch.tensor(action_mask.astype(np.bool_), device=self.device)
        masked_logits = logits.masked_fill(~mask, -1e9)
        probs = torch.softmax(masked_logits, dim=-1)
        _ensure_finite_tensor("ordering_probabilities", probs)
        entropy = torch.distributions.Categorical(probs=probs).entropy()
        if deterministic:
            action = int(torch.argmax(probs).item())
            log_prob = float(torch.log(probs[action] + 1e-8).item())
        else:
            dist = torch.distributions.Categorical(probs=probs)
            sample = dist.sample()
            action = int(sample.item())
            log_prob = float(dist.log_prob(sample).item())
        return PolicySelection(
            action=action,
            log_prob=log_prob,
            deterministic=deterministic,
            diagnostics={
                "normalized_observation": normalized_obs.tolist(),
                "logits": logits.detach().cpu().tolist(),
                "probabilities": probs.detach().cpu().tolist(),
                "entropy": float(entropy.item()),
                "action_mask": action_mask.astype(float).tolist(),
            },
        )

    def update(self, observation: np.ndarray, action_mask: np.ndarray, action: int, reward: float) -> dict[str, float]:
        normalized_obs = self._normalize_obs(observation, update_stats=False)
        obs = torch.tensor(normalized_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.policy(obs).squeeze(0)
        _ensure_finite_tensor("ordering_logits", logits)
        mask = torch.tensor(action_mask.astype(np.bool_), device=self.device)
        masked_logits = logits.masked_fill(~mask, -1e9)
        probs = torch.softmax(masked_logits, dim=-1)
        _ensure_finite_tensor("ordering_probabilities", probs)
        dist = torch.distributions.Categorical(probs=probs)
        action_tensor = torch.tensor(int(action), dtype=torch.int64, device=self.device)
        entropy = dist.entropy()
        reward_delta = float(reward) - self.reward_baseline
        self.reward_var = 0.95 * self.reward_var + 0.05 * (reward_delta ** 2)
        advantage = reward_delta / math.sqrt(self.reward_var + 1e-6)
        loss = -(dist.log_prob(action_tensor) * advantage + self.entropy_coef * entropy)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip_norm).item())
        self.optimizer.step()
        self.reward_baseline = 0.95 * self.reward_baseline + 0.05 * float(reward)
        self.update_count += 1
        return {
            "loss": float(loss.item()),
            "advantage": float(advantage),
            "baseline": float(self.reward_baseline),
            "entropy": float(entropy.item()),
            "grad_norm": grad_norm,
            "algorithm": self.algorithm_name,
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "state_dict": self.policy.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "reward_baseline": self.reward_baseline,
            "reward_var": self.reward_var,
            "update_count": self.update_count,
            "entropy_coef": self.entropy_coef,
            "grad_clip_norm": self.grad_clip_norm,
            "obs_norm": self.obs_norm.to_payload(),
            "algorithm_name": self.algorithm_name,
            "extra": extra or {},
        }
        _atomic_torch_save(payload, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "OrderingRLAgent":
        payload = torch.load(path, map_location=device)
        agent = cls(
            payload["obs_dim"],
            payload["action_dim"],
            lr=payload.get("optimizer_state", {}).get("param_groups", [{"lr": 1e-4}])[0]["lr"],
            entropy_coef=float(payload.get("entropy_coef", 0.02)),
            grad_clip_norm=float(payload.get("grad_clip_norm", 1.0)),
            device=device,
        )
        agent.policy.load_state_dict(payload["state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state"])
        agent.reward_baseline = float(payload.get("reward_baseline", 0.0))
        agent.reward_var = float(payload.get("reward_var", 1.0))
        agent.update_count = int(payload.get("update_count", 0))
        agent.obs_norm = RunningNorm.from_payload(payload.get("obs_norm", {}), agent.obs_dim)
        return agent


class GraspRLAgent:
    algorithm_name = "custom_reinforce_tanh_v2"

    def __init__(
        self,
        obs_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        lr: float = 1e-4,
        entropy_coef: float = 0.002,
        grad_clip_norm: float = 1.0,
        min_close_fraction: float = 0.25,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.action_dim = int(self.action_low.shape[0])
        self.device = torch.device(device)
        self.policy = GaussianPolicy(obs_dim, self.action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.reward_baseline = 0.0
        self.reward_var = 1.0
        self.update_count = 0
        self.entropy_coef = float(entropy_coef)
        self.grad_clip_norm = float(grad_clip_norm)
        self.min_close_fraction = float(min_close_fraction)
        self.obs_norm = RunningNorm(obs_dim)
        self.bound_low = np.asarray([self.action_low[0], self.action_low[1], self.action_low[2], self.action_low[3], self.min_close_fraction], dtype=np.float32)
        self.bound_high = np.asarray([self.action_high[0], self.action_high[1], self.action_high[2], self.action_high[3], 1.0], dtype=np.float32)

    def _normalize_obs(self, observation: np.ndarray, update_stats: bool) -> np.ndarray:
        if update_stats:
            self.obs_norm.update(observation)
        return self.obs_norm.normalize(observation)

    def _squash_action(self, raw_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squashed = torch.tanh(raw_action)
        low = torch.tensor(self.bound_low, dtype=torch.float32, device=self.device)
        high = torch.tensor(self.bound_high, dtype=torch.float32, device=self.device)
        scaled = low + (0.5 * (squashed + 1.0) * (high - low))
        return squashed, scaled

    def select_action(self, observation: np.ndarray, deterministic: bool = False) -> PolicySelection:
        normalized_obs = self._normalize_obs(observation, update_stats=True)
        obs = torch.tensor(normalized_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, std = self.policy(obs)
        mean = mean.squeeze(0)
        std = std.squeeze(0)
        _ensure_finite_tensor("grasp_mean", mean)
        _ensure_finite_tensor("grasp_std", std)
        if deterministic:
            raw_action = mean
        else:
            dist = torch.distributions.Normal(mean, std)
            raw_action = dist.rsample()
        squashed_action, scaled_action = self._squash_action(raw_action)
        dist = torch.distributions.Normal(mean, std)
        log_prob_tensor = dist.log_prob(raw_action) - torch.log(1.0 - squashed_action.pow(2) + EPS)
        log_prob = float(log_prob_tensor.sum().item())
        action = scaled_action.detach().cpu().numpy().astype(np.float32)
        saturation_flags = [
            bool(abs(float(action[i]) - float(self.bound_low[i])) < 1e-4 or abs(float(action[i]) - float(self.bound_high[i])) < 1e-4)
            for i in range(self.action_dim)
        ]
        return PolicySelection(
            action=action.tolist(),
            log_prob=log_prob,
            deterministic=deterministic,
            diagnostics={
                "normalized_observation": normalized_obs.tolist(),
                "raw_action": raw_action.detach().cpu().tolist(),
                "squashed_action": squashed_action.detach().cpu().tolist(),
                "bounded_action": action.tolist(),
                "action_mean": mean.detach().cpu().tolist(),
                "action_std": std.detach().cpu().tolist(),
                "action_saturation_flags": saturation_flags,
                "mapped_close_fraction": float(action[4]),
                "minimum_close_fraction": self.min_close_fraction,
            },
        )

    def update(self, observation: np.ndarray, raw_action: list[float], reward: float) -> dict[str, float]:
        normalized_obs = self._normalize_obs(observation, update_stats=False)
        obs = torch.tensor(normalized_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, std = self.policy(obs)
        mean = mean.squeeze(0)
        std = std.squeeze(0)
        _ensure_finite_tensor("grasp_mean", mean)
        _ensure_finite_tensor("grasp_std", std)
        dist = torch.distributions.Normal(mean, std)
        raw_action_tensor = torch.tensor(raw_action, dtype=torch.float32, device=self.device)
        squashed_action = torch.tanh(raw_action_tensor)
        log_prob = dist.log_prob(raw_action_tensor) - torch.log(1.0 - squashed_action.pow(2) + EPS)
        entropy = dist.entropy().sum()
        reward_delta = float(reward) - self.reward_baseline
        self.reward_var = 0.95 * self.reward_var + 0.05 * (reward_delta ** 2)
        advantage = reward_delta / math.sqrt(self.reward_var + 1e-6)
        loss = -(log_prob.sum() * advantage + self.entropy_coef * entropy)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip_norm).item())
        self.optimizer.step()
        self.reward_baseline = 0.95 * self.reward_baseline + 0.05 * float(reward)
        self.update_count += 1
        return {
            "loss": float(loss.item()),
            "advantage": float(advantage),
            "baseline": float(self.reward_baseline),
            "entropy": float(entropy.item()),
            "grad_norm": grad_norm,
            "algorithm": self.algorithm_name,
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "obs_dim": self.obs_dim,
            "action_low": self.action_low.tolist(),
            "action_high": self.action_high.tolist(),
            "state_dict": self.policy.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "reward_baseline": self.reward_baseline,
            "reward_var": self.reward_var,
            "update_count": self.update_count,
            "entropy_coef": self.entropy_coef,
            "grad_clip_norm": self.grad_clip_norm,
            "min_close_fraction": self.min_close_fraction,
            "obs_norm": self.obs_norm.to_payload(),
            "algorithm_name": self.algorithm_name,
            "extra": extra or {},
        }
        _atomic_torch_save(payload, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "GraspRLAgent":
        payload = torch.load(path, map_location=device)
        agent = cls(
            payload["obs_dim"],
            np.asarray(payload["action_low"], dtype=np.float32),
            np.asarray(payload["action_high"], dtype=np.float32),
            lr=payload.get("optimizer_state", {}).get("param_groups", [{"lr": 1e-4}])[0]["lr"],
            entropy_coef=float(payload.get("entropy_coef", 0.002)),
            grad_clip_norm=float(payload.get("grad_clip_norm", 1.0)),
            min_close_fraction=float(payload.get("min_close_fraction", 0.25)),
            device=device,
        )
        agent.policy.load_state_dict(payload["state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state"])
        agent.reward_baseline = float(payload.get("reward_baseline", 0.0))
        agent.reward_var = float(payload.get("reward_var", 1.0))
        agent.update_count = int(payload.get("update_count", 0))
        agent.obs_norm = RunningNorm.from_payload(payload.get("obs_norm", {}), agent.obs_dim)
        agent.bound_low = np.asarray([agent.action_low[0], agent.action_low[1], agent.action_low[2], agent.action_low[3], agent.min_close_fraction], dtype=np.float32)
        agent.bound_high = np.asarray([agent.action_high[0], agent.action_high[1], agent.action_high[2], agent.action_high[3], 1.0], dtype=np.float32)
        return agent
