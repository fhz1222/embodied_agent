"""回合运行器：E000（固定任务脚本，不使用大模型）与技能成功率统计。

E000 的执行规则：按任务目标顺序 pick → place；某个目标失败时最多重试 retries 次（物体仍在手里就从 place
接着做；执行前被拒绝的不重试，因为场景没变），
仍失败就停止。“报告完成”按方案 4.2：没有 Verifier 的配置，以计划中所有技能都 Execution Success 为准。
"""

from __future__ import annotations

from skills.contract import ErrorCode, ExecutionStatus, SkillHooks

from .evaluator import Evaluator
from .faults.injector import FaultInjector, plan_faults


def make_skillset(kind: str, adapter, hooks):
    if kind == "oracle":
        from skills.scripted.oracle import OracleSkillSet
        return OracleSkillSet(adapter, hooks)
    if kind == "teleport":
        from skills.teleport.teleport import TeleportSkillSet
        return TeleportSkillSet(adapter, hooks)
    raise ValueError(kind)


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif hasattr(v, "item") and getattr(v, "size", 2) == 1:
            out[k] = v.item()
    return out


def episode_id(task_id: str, init_id: int, fault_seed: int | None) -> str:
    return f"{task_id}-i{init_id:02d}" + (f"-f{fault_seed}" if fault_seed is not None else "")


def run_episode(adapter, init_id: int, kind: str = "oracle", fault_kinds: list[str] | None = None,
                fault_seed: int | None = None, retries: int = 0, on_reset=None) -> dict:
    task = adapter.task
    eid = episode_id(task.task_id, init_id, fault_seed if fault_kinds else None)
    adapter.reset(init_id, eid)
    if on_reset:
        on_reset(adapter)
    ev = Evaluator(adapter, task)
    ev.begin()
    faults = plan_faults(task, fault_kinds, fault_seed if fault_seed is not None else init_id) if fault_kinds else []
    hooks = FaultInjector(adapter, faults) if faults else SkillHooks()
    skills = make_skillset(kind, adapter, hooks)

    steps, invalid, stopped = [], False, False
    for obj, loc in task.goals:
        for attempt in range(retries + 1):
            pair_ok, give_up = True, False
            plan = [("pick", {"obj": obj}), ("place", {"target": loc})]
            if skills.held == obj:            # 上次失败在 place 之前、物体仍在手里：从 place 接着做
                plan = plan[1:]
            for skill, args in plan:
                held_before = skills.held
                r = skills.call(skill, **args)
                rec = r.to_dict()
                rec.update(attempt=attempt, gt_effect=ev.skill_effect(skill, args, held_before),
                           debug=_jsonable(skills.last_debug))
                steps.append(rec)
                if r.error_code is ErrorCode.SIM_ERROR:
                    invalid = True
                if not r.ok:
                    pair_ok = False
                    # 执行前被拒绝（如所有抓取都会碰到邻居）：场景没变，原样重试结果相同，不重试
                    give_up = r.execution_status is ExecutionStatus.REJECTED
                    break
            if pair_ok or invalid or give_up:
                break
        if not pair_ok or invalid:
            stopped = True
            break

    if isinstance(hooks, FaultInjector):
        hooks.detach()
    gt = ev.judge()
    reported = not stopped            # 每个目标的 (pick, place) 最终都 Execution Success
    return {
        "episode_id": eid, "task": task.task_id, "init": init_id, "kind": kind, "retries": retries,
        "faults": [f.__dict__ for f in faults], "fault_events": getattr(hooks, "events", []),
        "steps": steps, "reported_complete": bool(reported), "gt": gt, "invalid": invalid,
        "sim_steps": adapter.steps,
    }
