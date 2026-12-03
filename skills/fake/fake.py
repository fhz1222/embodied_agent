"""Fake Skills：不接物理仿真的符号世界，用于测试 Agent 流程、恢复分支和预算上限（方案 2.1）。

结果不计入评测。失败按脚本注入：script[(调用序号)] 或 per_skill[技能名] = [错误码, ...]（按次消耗）。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from ..contract import BaseSkillSet, ErrorCode, ExecutionStatus, SkillError, SkillHooks

FAIL_STATUS = {
    ErrorCode.BLOCKED: ExecutionStatus.REJECTED,
    ErrorCode.UNREACHABLE: ExecutionStatus.REJECTED,
    ErrorCode.TIMEOUT: ExecutionStatus.TIMEOUT,
}


@dataclass
class FakeWorld:
    """符号状态：物体 → 所在位置（"table" 表示在桌面上）。"""

    at: dict[str, str]
    locations: list[str]
    observations: dict[str, dict] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return dict(self.at)


class FakeSkillSet(BaseSkillSet):
    def __init__(self, world: FakeWorld, per_skill: dict[str, list[ErrorCode]] | None = None,
                 hooks: SkillHooks | None = None):
        super().__init__(list(world.at), list(world.locations), hooks)
        self.world = world
        self.per_skill = {k: list(v) for k, v in (per_skill or {}).items()}
        self._obs_seq = itertools.count()

    def _maybe_fail(self, skill: str):
        queue = self.per_skill.get(skill)
        if queue:
            code = queue.pop(0)
            if code is not None:
                if code is ErrorCode.OBJECT_DROPPED and self.held:
                    self.world.at[self.held] = "table"
                    self.held = None
                raise SkillError(FAIL_STATUS.get(code, ExecutionStatus.FAILED), code)

    def _observe(self) -> str:
        oid = f"fake-obs{next(self._obs_seq):04d}"
        self.world.observations[oid] = self.world.snapshot()
        return oid

    def _move(self, target: str) -> None:
        self._maybe_fail("move")

    def _pick(self, obj: str) -> None:
        self._maybe_fail("pick")
        self.world.at[obj] = "gripper"
        self.held = obj
        self.action_count += 1

    def _place(self, target: str) -> None:
        self._maybe_fail("place")
        self.world.at[self.held] = target
        self.held = None
        self.action_count += 1
