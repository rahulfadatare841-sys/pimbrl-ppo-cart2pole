from __future__ import annotations

import copy
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from gymnasium import spaces


def wrap(x):
    return ((x + np.pi) % (2.0 * np.pi)) - np.pi


def tolerance(x, margin, value_at_margin=0.1):
    x = np.asarray(x, dtype=np.float64)
    scale = np.sqrt(-2.0 * np.log(value_at_margin))
    d = np.abs(x) / margin
    out = np.exp(-0.5 * (d * scale) ** 2)
    return float(out) if out.ndim == 0 else out


class Cart2PoleEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 100}

    def __init__(self, render_mode=None, max_steps=1000):
        super().__init__()

        self.m_cart = 1.0
        self.m1, self.l1 = 0.1, 1.0
        self.m2, self.l2 = 0.1, 1.0
        self.g = 9.8
        self.force_scale = 10.0
        self.dt = 0.01
        self.max_steps = max_steps
        self.x_limit = 2.0
        self.ang_vel_limit = 10.0

        L1, L2 = self.l1 / 2.0, self.l2 / 2.0
        I1 = self.m1 * self.l1**2 / 12.0
        I2 = self.m2 * self.l2**2 / 12.0

        self._a = self.m1 * L1 + self.m2 * self.l1
        self._b = self.m2 * L2
        self._c = self.m2 * self.l1 * L2
        self._d11 = self.m_cart + self.m1 + self.m2
        self._d22 = self.m1 * L1**2 + self.m2 * self.l1**2 + I1
        self._d33 = self.m2 * L2**2 + I2
        self._T = np.array(
            [[1.0, 0.0, 0.0],
             [0.0, 1.0, 0.0],
             [0.0, 1.0, 1.0]]
        )

        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(8,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(1,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.state = np.zeros(6, dtype=np.float64)
        self.t = 0
        self._screen = None
        self._clock = None

    def _F(self, s, force):
        q = s[:3]
        qdot = s[3:]
        _, q2, q3 = q
        _, w2, w3 = qdot

        phi1 = q2
        phi2 = q2 + q3
        w1 = w2
        w2_abs = w2 + w3

        a, b, c = self._a, self._b, self._c
        s1, s2 = np.sin(phi1), np.sin(phi2)
        s12 = np.sin(phi1 - phi2)
        c1, c2 = np.cos(phi1), np.cos(phi2)
        c12 = np.cos(phi1 - phi2)

        D = np.array([
            [self._d11, a * c1, b * c2],
            [a * c1, self._d22, c * c12],
            [b * c2, c * c12, self._d33],
        ])
        M = self._T.T @ D @ self._T

        C_abs = np.array([
            [0.0, -a * s1 * w1, -b * s2 * w2_abs],
            [0.0, 0.0, c * s12 * w2_abs],
            [0.0, -c * s12 * w1, 0.0],
        ])
        C = self._T.T @ C_abs @ self._T

        G_abs = np.array([
            [0.0],
            [-a * self.g * s1],
            [-b * self.g * s2],
        ])
        G = self._T.T @ G_abs
        applied_force = np.array([[force], [0.0], [0.0]])

        qddot = np.linalg.solve(
            M + 1e-6 * np.eye(3),
            applied_force - C @ qdot.reshape(3, 1) - G,
        ).flatten()

        return np.concatenate((qdot, qddot))

    def _rk4(self, s, force):
        h = self.dt
        k1 = self._F(s, force)
        k2 = self._F(s + 0.5 * h * k1, force)
        k3 = self._F(s + 0.5 * h * k2, force)
        k4 = self._F(s + h * k3, force)
        return s + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def _obs(self):
        x, q2, q3, xd, w2, w3 = self.state
        return np.array(
            [x, np.cos(q2), np.sin(q2), np.cos(q3), np.sin(q3),
             xd, w2, w3],
            dtype=np.float32,
        )

    def _reward(self):
        x, q2, q3, _, w2, w3 = self.state
        upright = (np.array([np.cos(q2), np.cos(q2 + q3)]) + 1.0) / 2.0

        if abs(x) <= self.x_limit:
            centered = (1.0 + tolerance(x, margin=self.x_limit)) / 2.0
        else:
            centered = 0.1

        ang_vel = np.array([w2, w2 + w3])
        small_velocity = tolerance(
            ang_vel, margin=self.ang_vel_limit
        ).min()
        #small_velocity = (1.0 + small_velocity) / 2.0

        return float(upright.mean() * small_velocity * centered)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        noise = self.np_random.standard_t(df=3, size=3) * (0.05 / np.sqrt(3))
        self.state = np.array([
            0.01 * noise[0],
            np.pi + 0.01 * noise[1],
            0.01 * noise[2],
            0.0, 0.0, 0.0,
        ], dtype=np.float64)
        self.state[1:3] = wrap(self.state[1:3])
        self.t = 0
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(
            np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0
        ))
        self.state = self._rk4(self.state, a * self.force_scale)
        self.state[1:3] = wrap(self.state[1:3])
        self.t += 1

        reward = self._reward()
        # End the episode immediately if the cart leaves the permitted track.
        terminated = abs(self.state[0]) > self.x_limit
        truncated = self.t >= self.max_steps and not terminated

        if self.render_mode == "human":
            self.render()

        return self._obs(), reward, terminated, truncated, {}

    def render(self):
        if self.render_mode is None:
            return None

        import pygame

        W = H = 500
        scaling, off = 75.0, (250.0, 250.0)

        if self._screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self._screen = pygame.display.set_mode((W, H))
                pygame.display.set_caption("Cart2Pole")
            else:
                self._screen = pygame.Surface((W, H))

        if self._clock is None:
            self._clock = pygame.time.Clock()

        def px(p):
            return (off[0] + scaling * p[0], off[1] - scaling * p[1])

        def rect(center, length, width, ang):
            d = np.array([np.sin(ang), np.cos(ang)])
            n = np.array([np.cos(ang), -np.sin(ang)])
            c = np.asarray(center)
            return [
                px(c + sx * length / 2 * d + sy * width / 2 * n)
                for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))
            ]

        x, q2, q3 = self.state[:3]
        phi1, phi2 = q2, q2 + q3
        plot_x = ((x + self.x_limit) % (2 * self.x_limit)) - self.x_limit

        j1 = np.array([plot_x, 0.0])
        c1 = j1 + self.l1 / 2 * np.array([np.sin(phi1), np.cos(phi1)])
        j2 = j1 + self.l1 * np.array([np.sin(phi1), np.cos(phi1)])
        c2 = j2 + self.l2 / 2 * np.array([np.sin(phi2), np.cos(phi2)])

        surf = pygame.Surface((W, H))
        surf.fill((0, 0, 0))
        pygame.draw.polygon(
            surf, (150, 150, 150),
            rect([0, 0], 2 * self.x_limit, 0.08, np.pi / 2),
        )
        pygame.draw.polygon(
            surf, (200, 255, 0), rect(j1, 1.0, 0.4, np.pi / 2)
        )
        pygame.draw.polygon(
            surf, (72, 209, 204), rect(c1, self.l1, 0.2, phi1)
        )
        pygame.draw.polygon(
            surf, (72, 209, 204), rect(c2, self.l2, 0.2, phi2)
        )
        for joint in (j1, j2):
            pygame.draw.circle(
                surf, (205, 55, 0), px(joint), int(scaling * 0.2 / 1.8)
            )

        if self.render_mode == "human":
            self._screen.blit(surf, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None

        return np.transpose(
            np.array(pygame.surfarray.pixels3d(surf)), axes=(1, 0, 2)
        )

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self._screen = None
            self._clock = None


# Register the custom environment before calling gym.make().
gym.register(id="Cart2Pole-v0", entry_point=Cart2PoleEnv)
