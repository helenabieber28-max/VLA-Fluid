from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from utils.mechanics_math import clamp, deg_to_rad, normalized_angle_features


@dataclass
class FluidKitchenConfig:
    seed: int = 42
    dt: float = 0.05
    max_steps: int = 120
    cup_capacity_ml: float = 250.0
    target_fill_range: Tuple[float, float] = (0.55, 0.85)
    pour_start_angle_deg: float = 22.0
    max_tilt_angle_deg: float = 82.0
    max_angular_velocity_deg_s: float = 70.0
    spill_slosh_margin: float = 0.22
    success_tolerance: float = 0.05
    flow_gain: float = 0.95
    slosh_gain: float = 1.4
    flow_slosh_gain: float = 0.35
    slosh_damping: float = 1.8
    deformation_gain: float = 0.08

    @classmethod
    def from_dict(cls, data: Dict) -> 'FluidKitchenConfig':
        kwargs = dict(data)
        if 'target_fill_range' in kwargs:
            kwargs['target_fill_range'] = tuple(kwargs['target_fill_range'])
        return cls(**kwargs)


class FluidKitchenSim:
    """Lightweight pouring simulator for overnight policy experiments.

    The state tracks normalized fill level, liquid slosh, cup deformation,
    tilt angle, and angular velocity. It is intentionally simple enough to
    run thousands of episodes quickly while still exposing the failure modes
    needed for the report: overfill, slosh-induced spill, and late stopping.
    """

    obs_dim = 8
    action_dim = 1

    def __init__(self, config: FluidKitchenConfig, seed: Optional[int] = None):
        self.config = config
        self.rng = np.random.default_rng(config.seed if seed is None else seed)
        self.pour_start = deg_to_rad(config.pour_start_angle_deg)
        self.max_tilt = deg_to_rad(config.max_tilt_angle_deg)
        self.max_vel = deg_to_rad(config.max_angular_velocity_deg_s)
        self.reset()

    def reset(self, target_fill: Optional[float] = None) -> np.ndarray:
        cfg = self.config
        self.t = 0
        self.fill = 0.0
        self.slosh = float(self.rng.uniform(0.0, 0.025))
        self.deformation = 0.0
        self.angle = float(self.rng.uniform(0.0, deg_to_rad(4.0)))
        self.angular_velocity = 0.0
        self.source_remaining = 1.0
        self.spilled = False
        self.target_fill = float(
            target_fill
            if target_fill is not None
            else self.rng.uniform(cfg.target_fill_range[0], cfg.target_fill_range[1])
        )
        self.flow_scale = float(self.rng.uniform(0.85, 1.15))
        self.cup_stiffness = float(self.rng.uniform(0.85, 1.25))
        return self.observe()

    def observe(self) -> np.ndarray:
        sin_a, cos_a = normalized_angle_features(self.angle)
        remaining_to_target = self.target_fill - self.fill
        return np.array(
            [
                self.fill,
                self.slosh,
                self.deformation,
                sin_a,
                cos_a,
                self.angular_velocity / self.max_vel,
                self.target_fill,
                remaining_to_target,
            ],
            dtype=np.float32,
        )

    def expert_action(self) -> float:
        remaining = self.target_fill - self.fill
        slosh_brake = clamp(1.0 - 3.2 * self.slosh, 0.18, 1.0)
        if remaining > 0.36:
            desired = 0.76 * self.max_vel * slosh_brake
        elif remaining > 0.25:
            desired = 0.26 * self.max_vel * slosh_brake
        elif remaining > 0.18:
            desired = 0.02 * self.max_vel * slosh_brake
        else:
            desired = -0.92 * self.max_vel
        if self.fill > self.target_fill + 0.015 or self.slosh > 0.32:
            desired = -0.95 * self.max_vel
        return float(clamp(desired / self.max_vel, -1.0, 1.0))

    def baseline_action(self) -> float:
        if self.fill < self.target_fill - 0.03:
            return 0.68
        return -0.55

    def step(self, action: float) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        cfg = self.config
        action = float(clamp(action, -1.0, 1.0))
        prev_vel = self.angular_velocity
        self.angular_velocity = action * self.max_vel
        angular_acc = (self.angular_velocity - prev_vel) / cfg.dt
        self.angle = clamp(self.angle + self.angular_velocity * cfg.dt, 0.0, self.max_tilt)

        pour_gate = max(0.0, np.sin(self.angle - self.pour_start))
        flow = cfg.flow_gain * self.flow_scale * pour_gate * (1.0 + 0.25 * self.slosh)
        flow = min(flow, self.source_remaining / cfg.dt)
        transferred = flow * cfg.dt
        self.fill += transferred
        self.source_remaining = max(0.0, self.source_remaining - transferred)

        velocity_drive = cfg.slosh_gain * abs(self.angular_velocity / max(self.max_vel, 1e-6))
        acceleration_kick = 0.08 * abs(angular_acc) / max(self.max_vel / cfg.dt, 1e-6)
        flow_drive = cfg.flow_slosh_gain * flow
        self.slosh += cfg.dt * (velocity_drive + acceleration_kick + flow_drive - cfg.slosh_damping * self.slosh)
        self.slosh = float(clamp(self.slosh, 0.0, 0.6))

        self.deformation = float(
            cfg.deformation_gain
            * self.cup_stiffness
            * (0.65 * self.fill + 0.22 * self.slosh + 0.13 * self.angle / self.max_tilt)
        )

        self.t += 1
        spill_boundary = 1.0 + cfg.spill_slosh_margin * self.slosh - 0.3 * self.deformation
        self.spilled = self.spilled or self.fill > spill_boundary
        done = self.spilled or self.t >= cfg.max_steps or (
            self.fill >= self.target_fill and self.angle < self.pour_start * 0.6 and self.angular_velocity <= 0.0
        )
        fill_error = abs(self.target_fill - self.fill)
        success = (not self.spilled) and fill_error <= cfg.success_tolerance
        reward = -fill_error - 0.25 * self.slosh - (2.0 if self.spilled else 0.0) + (1.0 if success else 0.0)
        info = {
            'fill': float(self.fill),
            'target_fill': float(self.target_fill),
            'fill_error': float(fill_error),
            'slosh': float(self.slosh),
            'deformation': float(self.deformation),
            'angle': float(self.angle),
            'spilled': float(self.spilled),
            'success': float(success),
        }
        return self.observe(), float(reward), bool(done), info


def rollout(
    env: FluidKitchenSim,
    policy: Callable[[np.ndarray, FluidKitchenSim], float],
    target_fill: Optional[float] = None,
) -> Dict[str, object]:
    obs = env.reset(target_fill=target_fill)
    observations: List[np.ndarray] = []
    actions: List[float] = []
    infos: List[Dict[str, float]] = []
    done = False
    while not done:
        action = float(policy(obs, env))
        observations.append(obs.copy())
        actions.append(action)
        obs, _, done, info = env.step(action)
        infos.append(info)
    final = infos[-1]
    return {
        'observations': np.asarray(observations, dtype=np.float32),
        'actions': np.asarray(actions, dtype=np.float32).reshape(-1, 1),
        'infos': infos,
        'success': bool(final['success']),
        'spilled': bool(final['spilled']),
        'fill_error': float(final['fill_error']),
        'peak_slosh': float(max(i['slosh'] for i in infos)),
        'final_fill': float(final['fill']),
        'target_fill': float(final['target_fill']),
    }


def generate_expert_dataset(config: FluidKitchenConfig, episodes: int, seed: int) -> Dict[str, np.ndarray]:
    env = FluidKitchenSim(config, seed=seed)
    obs_parts: List[np.ndarray] = []
    action_parts: List[np.ndarray] = []
    episode_metrics: List[Tuple[float, float, float]] = []
    for _ in range(episodes):
        episode = rollout(env, lambda obs, e: e.expert_action())
        obs_parts.append(episode['observations'])
        action_parts.append(episode['actions'])
        episode_metrics.append((float(episode['success']), float(episode['spilled']), float(episode['fill_error'])))
    return {
        'observations': np.concatenate(obs_parts, axis=0),
        'actions': np.concatenate(action_parts, axis=0),
        'episode_metrics': np.asarray(episode_metrics, dtype=np.float32),
    }
