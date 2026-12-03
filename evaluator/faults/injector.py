"""运行时故障注入（方案 7.1）。注入计划只有 Evaluator 知道。

技能只在固定位置调用 SkillHooks 的回调，不知道计划内容。支持：
- slip：搬运途中物体滑落。按搬运进度触发（默认走完 30%～70% 路程之间随机一点），不按步数，
  避免 Phase 0 中“快到目标才掉、恰好落进目标”的运气好的掉落。
  方法：把物体和手指的摩擦系数临时降到 0.001（MuJoCo 取接触双方的较大值，只降物体无效），20 步后恢复。
- moved：夹爪到达物体上方、开始下降时，把物体瞬移到 8～15 cm 外，并做穿插校验。
- skill_fail：第 n 次调用某技能时，在软件层直接返回失败（TRANSIENT）。
- 视角被遮挡：待搭建遮挡物后实现。

同一回合的故障计划由 (任务, 初始状态编号, 故障种子) 确定，配对实验中各配置拿到相同的故障。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from skills.contract import ErrorCode, SkillHooks

SLIP_FRICTION = 0.001
SLIP_STEPS = 20


@dataclass(frozen=True)
class FaultSpec:
    kind: str                     # slip / moved / skill_fail
    obj: str | None = None        # 仿真物体名（slip / moved）
    skill: str | None = None      # skill_fail 针对的技能
    nth: int = 0                  # 第几次触发机会（从 0 计）
    progress: float = 0.5         # slip：搬运进度
    seed: int = 0


def plan_faults(task, kinds: list[str], seed: int) -> list[FaultSpec]:
    rng = np.random.default_rng(seed)
    objs = [task.scene.objects[o] for o, _ in task.goals]
    out = []
    for k in kinds:
        if k == "slip":
            out.append(FaultSpec("slip", obj=str(rng.choice(objs)), progress=float(rng.uniform(0.3, 0.7)), seed=seed))
        elif k == "moved":
            out.append(FaultSpec("moved", obj=str(rng.choice(objs)), seed=seed))
        elif k == "skill_fail":
            out.append(FaultSpec("skill_fail", skill=str(rng.choice(["pick", "place"])), seed=seed))
        else:
            raise ValueError(f"未知故障类型 {k}")
    return out


class FaultInjector(SkillHooks):
    """每个回合 reset 之后新建（LIBERO reset 会重建模型，旧的 model 引用作废）。"""

    def __init__(self, adapter, faults: list[FaultSpec]):
        self.ad, self.sa = adapter, adapter.privileged
        self.faults = list(faults)
        self.events: list[dict] = []
        self._fired: set[int] = set()
        self._count: dict[tuple, int] = {}
        self._orig_friction: dict[int, np.ndarray] = {}   # geom → 原始摩擦力（只记第一次）
        self._slip_left = 0                                 # 低摩擦还要保持的步数
        self.rng = np.random.default_rng([f.seed for f in faults] + [7] if faults else 0)
        adapter.add_step_hook(self._tick)

    def _occurrence(self, key) -> int:
        n = self._count.get(key, 0)
        self._count[key] = n + 1
        return n

    def _fire(self, i: int, **info):
        self._fired.add(i)
        self.events.append({"fault": asdict(self.faults[i]), "step": self.ad.steps, **info})

    # -- SkillHooks -------------------------------------------------------------
    def on_skill_start(self, skill, args):
        n = self._occurrence(("start", skill))
        for i, f in enumerate(self.faults):
            if i not in self._fired and f.kind == "skill_fail" and f.skill == skill and f.nth == n:
                self._fire(i, effective=True)
                return ErrorCode.TRANSIENT
        return None

    def on_stage(self, skill, stage, obj):
        if stage != "pre_grasp":
            return
        n = self._occurrence(("pre_grasp", obj))
        for i, f in enumerate(self.faults):
            if i not in self._fired and f.kind == "moved" and f.obj == obj and f.nth == n:
                self._fire(i, effective=self._move_object(obj))

    def on_step(self, skill, stage, progress):
        if stage != "transport":
            return
        for i, f in enumerate(self.faults):
            if i in self._fired or f.kind != "slip" or progress < f.progress:
                continue
            if self.sa.touching_gripper(f.obj):
                self._start_slip(f.obj)
                self._fire(i, effective=True, progress=round(progress, 3))

    # -- 实现 -------------------------------------------------------------------
    def _start_slip(self, obj):
        m = self.sa.sim.model
        geoms = list(self.sa.geoms(obj, collision_only=False)) + self.sa.gripper_geoms()
        for g in geoms:                       # 已经处在低摩擦的 geom 不再覆盖原值
            self._orig_friction.setdefault(int(g), m.geom_friction[g].copy())
        m.geom_friction[geoms] = [SLIP_FRICTION, 0, 0]
        self._slip_left = SLIP_STEPS

    def _restore_friction(self):
        for g, f0 in self._orig_friction.items():
            self.sa.sim.model.geom_friction[g] = f0
        self._orig_friction.clear()
        self._slip_left = 0

    def _tick(self):
        if not self._orig_friction:
            return
        self._slip_left -= 1
        if self._slip_left <= 0:
            self._restore_friction()

    def _move_object(self, obj, tries: int = 30) -> bool:
        q0 = self.sa.qpos(obj)
        for _ in range(tries):
            d = self.rng.uniform(0.08, 0.15)
            a = self.rng.uniform(-np.pi, np.pi)
            yaw = self.rng.uniform(-np.pi, np.pi)
            pos = q0[:3] + [d * np.cos(a), d * np.sin(a), 0.0]
            quat = _quat_mul([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], q0[3:])
            self.sa.set_pose(obj, pos, quat)
            if self.sa.penetration(obj) >= -0.001 and abs(pos[0]) < 0.35 and abs(pos[1]) < 0.4:
                return True
        self.sa.set_pose(obj, q0[:3], q0[3:])     # 找不到合理位姿：还原，记为未生效
        return False

    def detach(self):
        self._restore_friction()


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
