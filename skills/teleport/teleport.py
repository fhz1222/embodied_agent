"""瞬移技能：直接设置物体位姿，产生真实画面但不经过抓取控制（方案 2.1、4.2）。

用途：开发 Verifier、生成带标注的检查数据、观察技能理想情况下的 Agent 上限；结果不计入主实验。

- pick：只在逻辑上“拿起”，物体留在原处（Verifier 数据需要“拿在手里”的画面时再扩展）。
- place：把物体瞬移到目标位置（直立，保持原偏航角），空跑等物理稳定，再做合理性校验：
  设置后与其他物体穿插（还原位姿）、或稳定后位置偏移过大，返回 FAILED / BLOCKED。
  漂移是物理上的放置失败，要计入统计；SIM_ERROR 只留给仿真器本身的异常。
- place_variant 可以按要求放偏、放倒，用于生成 FAILURE 样本。
"""

from __future__ import annotations

import numpy as np

from ..contract import BaseSkillSet, ErrorCode, ExecutionStatus, SkillError, SkillHooks
from ..scripted.geometry import free_spot

SETTLE = 20
PENETRATION_TOL = -0.001
DRIFT_TOL = 0.01


class TeleportSkillSet(BaseSkillSet):
    def __init__(self, adapter, hooks: SkillHooks | None = None):
        task = adapter.task
        super().__init__(list(task.scene.objects), list(task.scene.locations), hooks)
        self.ad, self.sa, self.scene = adapter, adapter.privileged, task.scene
        self.variant = {"offset_xy": (0.0, 0.0), "tilt_deg": 0.0}

    def _settle(self, n=SETTLE):
        a = np.zeros(self.sa.env.action_dim)
        a[-1] = -1.0
        for _ in range(n):
            self.ad.step(a)
            self.action_count += 1

    def _observe(self) -> str:
        return self.ad.observe().observation_id

    def _move(self, target: str) -> None:
        pass                                  # 瞬移技能不移动机械臂

    def _pick(self, obj: str) -> None:
        self.held = obj

    def _place(self, target: str) -> None:
        name = self.scene.objects[self.held]
        loc = self.scene.locations[target]
        pts = self.sa.points(name)
        center = (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
        lift = self.sa.pos(name)[2] - pts[:, 2].min()        # 物体原点到底部的高度
        others = np.concatenate([self.sa.points(n) for n in self.sa.object_names() if n != name])
        if loc.kind == "region":
            c, half = self.sa.site_pos(loc.sim_name), self.sa.site_half_size(loc.sim_name)
            radius = float(np.linalg.norm(pts[:, :2] - center, axis=1).max())
            xy, _ = free_spot(c, np.maximum(half - 0.01, 0), others, radius, pts[:, 2].min())
            bottom = pts[:, 2].min()
        else:
            tp = self.sa.points(loc.sim_name)
            xy = (tp[:, :2].min(0) + tp[:, :2].max(0)) / 2
            bottom = tp[:, 2].max() + (0.0 if loc.kind == "surface" else 0.01)   # 容器：放在口沿上方落入
        xy = xy + np.asarray(self.variant["offset_xy"])
        origin_offset = self.sa.pos(name)[:2] - center
        q = self.sa.qpos(name)[3:]
        if self.variant["tilt_deg"]:
            from scipy.spatial.transform import Rotation as R
            r = R.from_rotvec([np.radians(self.variant["tilt_deg"]), 0, 0]) * R.from_quat([*q[1:], q[0]])
            x, y, z, w = r.as_quat()
            q = np.array([w, x, y, z])
        target = np.array([*(xy + origin_offset), bottom + lift + 0.002])
        q0 = self.sa.qpos(name)
        self.sa.set_pose(name, target, q)
        if self.sa.penetration(name) < PENETRATION_TOL and loc.kind != "container":
            self.sa.set_pose(name, q0[:3], q0[3:])          # 还原：不能把物体留在穿插的位姿上
            raise SkillError(ExecutionStatus.FAILED, ErrorCode.BLOCKED)
        self._settle()
        drift = np.linalg.norm(self.sa.pos(name)[:2] - target[:2])
        if drift > DRIFT_TOL and not self.variant["tilt_deg"] and loc.kind != "container":
            raise SkillError(ExecutionStatus.FAILED, ErrorCode.BLOCKED)
        self.held = None
