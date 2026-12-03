"""独立评测器：唯一读取真实任务状态并给出 Ground Truth 的模块（方案 3.1、第五节）。

Ground Truth 成功 = 每个目标都满足 LIBERO 谓词，物体已松手；放到表面 / 桌面区域的目标还要求直立
（倾斜 < UPRIGHT_DEG）。

直立要求来自可行性测试：杯子压在盘沿上倒下时，LIBERO 谓词仍判成功（phase1/feasibility/REPORT.md）。
放进容器（篮子）的目标不要求直立：物体倒在篮子里，“放进篮子”这个任务也已完成（与 LIBERO 原判定一致）。
"""

from __future__ import annotations

import numpy as np

UPRIGHT_DEG = 30.0
LIFTED = 0.03       # pick 的真实效果：物体比回合开始时高出 3 cm 且与夹爪接触
MOVED = 0.02        # 非目标物体位移超过 2 cm 记为碰动


class Evaluator:
    def __init__(self, adapter, task):
        self.sa, self.task = adapter.privileged, task
        self.start: dict[str, np.ndarray] = {}

    def begin(self) -> None:
        """reset 并稳定后调用：记录初始位姿与各物体朝上的轴。"""
        self.sa.remember_up()
        self.start = {n: self.sa.pos(n) for n in self.sa.object_names()}

    def _goal_state(self, obj_sym: str, loc_sym: str) -> dict:
        sc = self.task.scene
        name, loc = sc.objects[obj_sym], sc.locations[loc_sym]
        pred = self.sa.predicate(loc.predicate, name, loc.predicate_target)
        tilt = self.sa.tilt_deg(name)
        held = self.sa.touching_gripper(name)
        upright = tilt < UPRIGHT_DEG
        need_upright = loc.kind != "container"
        return {"obj": obj_sym, "target": loc_sym, "predicate": pred, "tilt": round(tilt, 1),
                "upright": upright, "released": not held,
                "ok": bool(pred and not held and (upright or not need_upright))}

    def skill_effect(self, skill: str, args: dict, held_before: str | None) -> bool | None:
        """技能调用的真实效果（用于按技能统计成功率，Phase 1 关卡）。"""
        sc = self.task.scene
        if skill == "pick":
            name = sc.objects.get(args["obj"])
            if name is None:
                return False
            return bool(self.sa.pos(name)[2] - self.start[name][2] > LIFTED and self.sa.touching_gripper(name))
        if skill == "place":
            if held_before is None or args["target"] not in sc.locations:
                return False
            return self._goal_state(held_before, args["target"])["ok"]
        return None

    def judge(self) -> dict:
        goals = [self._goal_state(o, loc) for o, loc in self.task.goals]
        goal_objs = {self.task.scene.objects[o] for o, _ in self.task.goals}
        containers = {L.sim_name for L in self.task.scene.locations.values()}
        moved = [n for n, p in self.start.items()
                 if n not in goal_objs and n not in containers and np.linalg.norm(self.sa.pos(n) - p) > MOVED]
        success = all(g["ok"] for g in goals) if self.task.feasible else None
        return {"success": success, "goals": goals, "collateral": moved,
                "predicate_only_success": all(g["predicate"] for g in goals)}
