"""Environment Adapter。

两个面向：
- EnvironmentAdapter 本身：技能层用（step、特权访问 `privileged`）。
- AgentView（agent_view()）：Agent 唯一能拿到的环境接口，只有任务的公开部分和白名单过滤后的观测。
"""

from __future__ import annotations

import itertools
from collections import OrderedDict

import numpy as np

from .libero_sim import LiberoSim
from .observation import Observation, filter_obs
from .privileged import SimAccess

OBS_KEEP = 128   # 观测缓存上限（只按 ID 引用）


class EnvironmentAdapter:
    def __init__(self, task, render: bool = True, size: int = 256):
        self.task = task
        self.sim = LiberoSim(task, render=render, size=size)
        self.privileged = SimAccess(self.sim)
        self.episode_id: str | None = None
        self.steps = 0
        self._raw: dict | None = None
        self._obs: OrderedDict[str, Observation] = OrderedDict()
        self._seq = itertools.count()
        self._step_hooks: list = []

    # -- 回合 -------------------------------------------------------------------
    def reset(self, init_id: int, episode_id: str) -> Observation:
        self.episode_id, self.steps = episode_id, 0
        self._obs.clear()
        self._step_hooks.clear()             # 钩子按回合注册（故障注入器、录像）
        self._raw = self.sim.reset(init_id)
        return self.observe()

    # -- 技能层使用 -------------------------------------------------------------
    def step(self, action: np.ndarray) -> None:
        self._raw = self.sim.step(action)
        self.steps += 1
        for h in self._step_hooks:
            h()

    def add_step_hook(self, fn) -> None:
        """每个仿真步之后调用（录像、故障注入的“恢复摩擦”等）。"""
        self._step_hooks.append(fn)

    def proprio(self) -> dict[str, np.ndarray]:
        return filter_obs(self._raw)[1]

    # -- 观测 -------------------------------------------------------------------
    def observe(self) -> Observation:
        images, proprio = filter_obs(self._raw)
        oid = f"{self.episode_id}-obs{next(self._seq):04d}"
        ob = Observation(oid, self.steps, images, proprio)
        self._obs[oid] = ob
        while len(self._obs) > OBS_KEEP:
            self._obs.popitem(last=False)
        return ob

    def get_observation(self, oid: str) -> Observation | None:
        return self._obs.get(oid)

    def agent_view(self) -> "AgentView":
        return AgentView(self)

    def close(self):
        self.sim.close()


class AgentView:
    """Agent 侧的环境接口：不暴露仿真对象、物体位姿和成功判定。"""

    __slots__ = ("_get", "task")

    def __init__(self, adapter: EnvironmentAdapter):
        self._get = adapter.get_observation
        self.task = adapter.task.public()

    def get_observation(self, oid: str) -> Observation | None:
        return self._get(oid)
