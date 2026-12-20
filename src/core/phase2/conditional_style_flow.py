"""Conditional rectified flow over unit deformation-style directions."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ConditionalStyleFlowConfig:
    style_dim: int = 8
    condition_dim: int = 128
    hidden_dim: int = 128
    depth: int = 4
    integration_steps: int = 8
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if (
            min(
                self.style_dim,
                self.condition_dim,
                self.hidden_dim,
                self.depth,
                self.integration_steps,
            )
            <= 0
        ):
            raise ValueError("style-flow dimensions must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("style-flow epsilon must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ConditionalStyleFlow(nn.Module):
    """Minimal carrier-conditioned velocity MLP for rectified flow."""

    def __init__(self, config: ConditionalStyleFlowConfig = ConditionalStyleFlowConfig()) -> None:
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        input_dim = config.style_dim + 1 + config.condition_dim
        for layer_index in range(config.depth):
            layers.append(
                nn.Linear(
                    input_dim if layer_index == 0 else config.hidden_dim,
                    config.hidden_dim,
                )
            )
            layers.append(nn.SiLU())
        layers.append(nn.Linear(config.hidden_dim, config.style_dim))
        self.velocity = nn.Sequential(*layers)

    def forward(self, state: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        if state.ndim != 2 or int(state.shape[-1]) != self.config.style_dim:
            raise ValueError("style state must be BxD")
        if condition.shape != (state.shape[0], self.config.condition_dim):
            raise ValueError("style condition shape mismatch")
        if time.ndim == 1:
            time = time[:, None]
        if time.shape != (state.shape[0], 1):
            raise ValueError("style time must be B or Bx1")
        return self.velocity(torch.cat([state, time, condition], dim=-1))

    def flow_matching_loss(
        self,
        target_direction: Tensor,
        condition: Tensor,
        *,
        noise_direction: Tensor | None = None,
        time: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        target = F.normalize(target_direction, dim=-1, eps=self.config.epsilon)
        noise = torch.randn_like(target) if noise_direction is None else noise_direction.to(target)
        noise = F.normalize(noise, dim=-1, eps=self.config.epsilon)
        if time is None:
            time = torch.rand((target.shape[0], 1), device=target.device, dtype=target.dtype)
        elif time.ndim == 1:
            time = time[:, None]
        state = (1.0 - time) * noise + time * target
        velocity_target = target - noise
        velocity = self(state, time, condition)
        loss = F.mse_loss(velocity, velocity_target)
        return loss, {
            "state": state,
            "time": time,
            "noise_direction": noise,
            "target_direction": target,
            "velocity": velocity,
            "velocity_target": velocity_target,
        }

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        *,
        noise_direction: Tensor | None = None,
        steps: int | None = None,
    ) -> Tensor:
        count = int(condition.shape[0])
        if noise_direction is None:
            state = torch.randn(
                (count, self.config.style_dim),
                device=condition.device,
                dtype=condition.dtype,
            )
        else:
            state = noise_direction.to(condition)
        state = F.normalize(state, dim=-1, eps=self.config.epsilon)
        integration_steps = int(steps or self.config.integration_steps)
        if integration_steps <= 0:
            raise ValueError("integration steps must be positive")
        step_size = 1.0 / float(integration_steps)
        for step in range(integration_steps):
            time = torch.full(
                (count, 1),
                float(step) / float(integration_steps),
                device=state.device,
                dtype=state.dtype,
            )
            state = state + step_size * self(state, time, condition)
        return F.normalize(state, dim=-1, eps=self.config.epsilon)


__all__ = ["ConditionalStyleFlow", "ConditionalStyleFlowConfig"]
