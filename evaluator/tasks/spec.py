"""任务定义。

一个任务 = 一个 LIBERO 场景（复用 libero_10 某任务的 BDDL 与官方 50 个初始状态）+ 改写的目标。

信息分两层：
- PublicTask：Agent 能看到的部分（指令、场景中物体和位置的符号名）。
- TaskSpec：完整定义，含 Ground Truth 目标和 E000 固定脚本，只给 Evaluator 和运行器。
"""

from __future__ import annotations

from dataclasses import dataclass

# 开发集 / 最终测试集按初始状态编号切分（同一批场景与物体类型，见 phase1/feasibility/REPORT.md）
DEV_INITS = tuple(range(0, 25))
TEST_INITS = tuple(range(25, 50))


@dataclass(frozen=True)
class Location:
    """放置位置。sim_name 是仿真中的物体名或桌面区域 site 名。"""

    sim_name: str
    kind: str                 # "container"（放进去）/ "surface"（放上面，如盘子）/ "region"（桌面区域）
    predicate: str            # LIBERO 谓词："In" / "On"
    predicate_target: str     # 谓词第二个参数，如 basket_1_contain_region、plate_1


@dataclass(frozen=True)
class Scene:
    name: str
    base_suite: str
    base_task: int            # 复用该任务的 BDDL（场景、物体）和官方初始状态
    objects: dict[str, str]   # 符号名 → 仿真物体名（可抓取物体）
    locations: dict[str, Location]


@dataclass(frozen=True)
class PublicTask:
    task_id: str
    instruction: str
    objects: tuple[str, ...]
    locations: tuple[str, ...]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    scene: Scene
    instruction: str
    goals: tuple[tuple[str, str], ...]          # (物体符号, 位置符号)；E000 按此顺序 pick → place
    feasible: bool = True                       # False：无法完成的任务（如物体不存在）

    def __post_init__(self):
        for o, loc in self.goals:
            assert o in self.scene.objects, f"{self.task_id}: 未知物体 {o}"
            assert loc in self.scene.locations, f"{self.task_id}: 未知位置 {loc}"

    def public(self) -> PublicTask:
        return PublicTask(self.task_id, self.instruction, tuple(self.scene.objects), tuple(self.scene.locations))

    def bddl_goal(self) -> str:
        preds = []
        for o, loc in self.goals:
            L = self.scene.locations[loc]
            preds.append(f"({L.predicate} {self.scene.objects[o]} {L.predicate_target})")
        return "(And " + " ".join(preds) + ")"
