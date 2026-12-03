"""Oracle-assisted 脚本技能：读取仿真真实位姿完成 Observe / Move / Pick / Place。

披露要求（方案 5.2）：本技能使用仿真特权信息，README 与实验报告必须写明。

成功 / 失败的判定只用机器人自身状态（夹爪开度），不读 Ground Truth：
SkillResult 表示 Execution Success，和 Evaluator 的判定相互独立。
"""

from __future__ import annotations

import numpy as np

from ..contract import BaseSkillSet, ErrorCode, ExecutionStatus, SkillError, SkillHooks
from .arm import Arm
from .geometry import collides, free_spot, grasp_candidates, yaw_rot

HOVER, LIFT, DESCEND = 0.10, 0.20, 0.01
HOLDING_WIDTH = 0.003       # 夹住物体后的最小开度：空抓约 1 mm，杯沿约 6 mm
CLEARANCE = 0.03            # 悬停 / 搬运时高出附近物体的余量
REGION_MARGIN = 0.01        # 区域内选点时，物体中心离区域边界的最小距离
CONTAINER_FLOOR = 0.015     # 容器底板厚度估计


class OracleSkillSet(BaseSkillSet):
    def __init__(self, adapter, hooks: SkillHooks | None = None, collision_check: bool = True):
        task = adapter.task
        super().__init__(list(task.scene.objects), list(task.scene.locations), hooks)
        self.ad = adapter
        self.sa = adapter.privileged
        self.scene = task.scene
        self.collision_check = collision_check
        self.arm = Arm(self.sa, self._step)
        self.down = self.arm.rot()          # reset 后夹爪竖直向下
        self.finger_down = self.sa.finger_axis_xy()   # 竖直向下姿态时两指连线方向
        self.rot = self.down
        self._skill, self._stage = "", ""
        self._transport = None              # (起点 xy, 终点 xy)
        self._grip = None                   # 抓取时记录：偏移、桌面高度、物体半径

    # -- 底层 -------------------------------------------------------------------
    def _step(self, action):
        self.ad.step(action)
        self.action_count += 1
        self.hooks.on_step(self._skill, self._stage, self._progress())

    def _progress(self) -> float:
        if self._stage != "transport" or self._transport is None:
            return 0.0
        a, b = self._transport
        total = np.linalg.norm(b - a)
        if total < 1e-6:
            return 1.0
        return float(np.clip(1 - np.linalg.norm(self.arm.pos()[:2] - b) / total, 0, 1))

    def _set_stage(self, stage: str, obj: str | None = None):
        self._stage = stage
        self.hooks.on_stage(self._skill, stage, obj)

    def _width(self) -> float:
        q = self.ad.proprio()["robot0_gripper_qpos"]
        return float(q[0] - q[1])

    def _others(self, *exclude: str) -> np.ndarray:
        pts = [self.sa.points(n) for n in self.sa.object_names() if n not in exclude]
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    def _raise_to(self, z: float, grip: float):
        p = self.arm.pos()
        if p[2] < z - 0.005:
            self.arm.go([p[0], p[1], z], self.rot, grip)

    # -- 技能 -------------------------------------------------------------------
    def _observe(self) -> str:
        return self.ad.observe().observation_id

    def _move(self, target: str) -> None:
        self._skill = "move"
        xy, _ = self._location_xy(target)
        grip = 1.0 if self.held else -1.0
        held = [self.scene.objects[self.held]] if self.held else []
        z = self._others(*held)[:, 2].max() + CLEARANCE + 0.1
        self._raise_to(z, grip)
        if not self.arm.go([*xy, z], self.rot, grip):
            raise SkillError(ExecutionStatus.FAILED, ErrorCode.UNREACHABLE)

    def _pick(self, obj: str) -> None:
        self._skill = "pick"
        name = self.scene.objects[obj]
        pts = self.sa.points(name)
        others = self._others(name)
        cands = grasp_candidates(pts, "mug" in name)
        if not cands:                         # 两个方向都比夹爪最大张开宽：不是被挡住，是抓不了
            raise SkillError(ExecutionStatus.REJECTED, ErrorCode.UNREACHABLE)
        grip_local = self.sa.gripper_body_points_local(self.arm.site)
        plan = None
        for i, (gp, close) in enumerate(cands):
            rot = yaw_rot(self.down, self.finger_down, close)
            if not self.collision_check or not collides(grip_local, rot, gp, others):
                plan = (gp, rot, i)
                break
        if plan is None:
            raise SkillError(ExecutionStatus.REJECTED, ErrorCode.BLOCKED)
        gp, self.rot, self.last_debug["grasp_candidate"] = plan

        near = others[np.linalg.norm(others[:, :2] - gp[:2], axis=1) < 0.25]
        hover_z = max(gp[2] + HOVER, (near[:, 2].max() if len(near) else 0) + CLEARANCE)
        self._raise_to(hover_z, -1.0)
        self.arm.go([*gp[:2], hover_z], self.rot, -1.0)
        self._set_stage("pre_grasp", name)           # 故障“目标被挪动”在这里注入
        self.arm.go(gp, self.rot, -1.0, max_step=DESCEND)
        self.arm.hold(gp, self.rot, 1.0, 20)
        ref = self.sa.points(name)
        bottom = np.array([*((ref[:, :2].min(0) + ref[:, :2].max(0)) / 2), ref[:, 2].min()])
        radius = float(np.linalg.norm(ref[:, :2] - bottom[:2], axis=1).max())
        offset = self.arm.pos() - bottom
        self.arm.go(gp + [0, 0, LIFT], self.rot, 1.0)
        if self._width() < HOLDING_WIDTH:
            self.arm.hold(self.arm.pos(), self.rot, -1.0, 15)
            raise SkillError(ExecutionStatus.FAILED, ErrorCode.GRASP_FAILED)
        self.held = obj
        self._grip = {"offset": offset, "table_z": pts[:, 2].min(), "radius": radius}
        self._set_stage("grasped", name)

    def _place(self, target: str) -> None:
        self._skill = "place"
        name = self.scene.objects[self.held]
        bottom_xy, bottom_z = self._location_xy(target, placing=name)
        goal = np.array([*bottom_xy, bottom_z]) + self._grip["offset"]
        others = self._others(name)
        travel = max(self.arm.pos()[2], goal[2] + 0.08,
                     others[:, 2].max() + CLEARANCE + self._grip["offset"][2])
        self._raise_to(travel, 1.0)
        self._transport = (self.arm.pos()[:2].copy(), goal[:2].copy())
        self._set_stage("transport", name)           # 故障“滑落”按搬运进度注入
        self.arm.go([*goal[:2], travel], self.rot, 1.0)
        self._transport = None
        if self._width() < HOLDING_WIDTH:
            self.held, self._grip = None, None
            self.arm.hold(self.arm.pos(), self.rot, -1.0, 15)
            raise SkillError(ExecutionStatus.FAILED, ErrorCode.OBJECT_DROPPED)
        self._set_stage("release", name)
        self.arm.go(goal, self.rot, 1.0, max_step=DESCEND)
        self.arm.hold(goal, self.rot, -1.0, 15)
        self.arm.go(goal + [0, 0, HOVER], self.rot, -1.0)
        self.held, self._grip = None, None
        self.rot = self.down
        self._set_stage("done", name)

    # -- 位置 -------------------------------------------------------------------
    def _location_xy(self, target: str, placing: str | None = None) -> tuple[np.ndarray, float]:
        """位置符号 → (物体底部中心的目标 xy, 目标底部高度)。"""
        loc = self.scene.locations[target]
        if loc.kind == "region":
            center, half = self.sa.site_pos(loc.sim_name), self.sa.site_half_size(loc.sim_name)
            if placing is None:
                return center[:2], center[2]
            g = self._grip
            xy, clear = free_spot(center, np.maximum(half - REGION_MARGIN, 0), self._others(placing),
                                  g["radius"], g["table_z"])
            self.last_debug["region_clearance"] = clear
            if clear < 0:
                raise SkillError(ExecutionStatus.REJECTED, ErrorCode.BLOCKED)
            return xy, g["table_z"] + 0.005
        tp = self.sa.points(loc.sim_name)
        xy = (tp[:, :2].min(0) + tp[:, :2].max(0)) / 2
        if loc.kind == "container" and placing is not None:
            # 容器里可能已有物品：物体中心的可选范围 = 内壁（外包围盒减壁厚）减物体半径，
            # 且不超出谓词区域；第一件靠角落放，之后的选离已有物品最远的点
            # 选点范围 = 谓词区域减半个物体半径。对比过“外包围盒减壁厚再减半径”：
            # 靠角落的物体会顺斜壁倒下，S2 开发集三个任务 48/75 vs 64/75（2026-12-03）
            r = self._grip["radius"]
            half = self.sa.site_half_size(loc.predicate_target) - r / 2
            xy, clear = free_spot(np.array([*xy, 0.0]), np.maximum(half, 0.005), self._others(placing, loc.sim_name),
                                  r, tp[:, 2].min(), prefer="edge")
            # 余量只记日志，不据此拒绝：篮子里的物品常斜靠或躺倒，按平面占位算“放不下”时，
            # 在上面松手多半仍能落进篮子。试过余量 < 0 就拒绝：滑落 + 重试的任务成功 105 → 87，
            # 虚报 52 → 39，得不偿失（2026-12-03）。区域放置的判断不变。
            self.last_debug["container_clearance"] = clear
            # 尽量低处松手：物体底部接近容器底，同时夹爪（相对物体底部高 offset_z）留在口沿以上
            rim, floor = tp[:, 2].max(), tp[:, 2].min() + CONTAINER_FLOOR
            return xy, max(floor, rim + 0.01 - self._grip["offset"][2])
        return xy, tp[:, 2].max() + 0.005
