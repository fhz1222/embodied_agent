"""末端执行器闭环控制（由 phase0/test_eef_control.py 的 Arm 移植）。

控制器：robosuite OSC_POSE，delta 输入，基座坐标系；动作 1.0 对应每步 5 cm / 0.5 rad。
外面套比例闭环，把世界坐标目标换算成 delta 动作。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R

POS_SCALE = 0.05
ROT_SCALE = 0.5
REACH_TOL = 0.005


class Arm:
    def __init__(self, sim_access, step_fn: Callable[[np.ndarray], None]):
        self.sa = sim_access
        self._step = step_fn
        robot = self.sa.env.robots[0]
        sid = robot.eef_site_id            # robosuite 1.5 是 {"right": id}，1.4（LIBERO）是 int
        self.site = sid["right"] if isinstance(sid, dict) else sid
        base = self.sa.sim.model.body_name2id(robot.robot_model.root_body)
        self.base_R = self.sa.sim.data.body_xmat[base].reshape(3, 3).copy()
        self.action_dim = self.sa.env.action_dim

    def pos(self) -> np.ndarray:
        return self.sa.sim.data.site_xpos[self.site].copy()

    def rot(self) -> R:
        return R.from_matrix(self.sa.sim.data.site_xmat[self.site].reshape(3, 3))

    def action(self, target_pos, target_rot: R, grip: float, max_step: float = POS_SCALE) -> np.ndarray:
        dp = self.base_R.T @ (np.asarray(target_pos) - self.pos())
        n = np.linalg.norm(dp)
        if n > max_step:
            dp *= max_step / n
        dr = self.base_R.T @ (target_rot * self.rot().inv()).as_rotvec()
        a = np.zeros(self.action_dim)
        a[:3] = np.clip(dp / POS_SCALE, -1, 1)
        a[3:6] = np.clip(dr / ROT_SCALE, -1, 1)
        a[6] = grip
        return a

    def go(self, target_pos, target_rot: R, grip: float, max_steps: int = 250, tol: float = REACH_TOL,
           max_step: float = POS_SCALE, settle_steps: int = 3, still: float = 0.0005, hold: int = 10) -> bool:
        """闭环移动；“到达”= 误差 < tol 且连续 settle_steps 步几乎不动（不是路过）。之后再保持 hold 步。"""
        target_pos = np.asarray(target_pos, dtype=float)
        calm, prev, reached = 0, self.pos(), False
        for _ in range(max_steps):
            self._step(self.action(target_pos, target_rot, grip, max_step))
            cur = self.pos()
            calm = calm + 1 if (np.linalg.norm(target_pos - cur) < tol and np.linalg.norm(cur - prev) < still) else 0
            prev = cur
            if calm >= settle_steps:
                reached = True
                break
        self.hold(target_pos, target_rot, grip, hold)
        return reached

    def hold(self, target_pos, target_rot: R, grip: float, n: int) -> None:
        for _ in range(n):
            self._step(self.action(target_pos, target_rot, grip))
