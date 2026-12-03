"""批量运行任务回合，输出逐回合 JSONL 与汇总（E000 / 技能成功率 / 故障注入）。

用法（conda 环境 libero，在仓库根目录）：
    python scripts/run_tasks.py                                  # 开发集任务 × 开发集初始状态，Oracle 技能
    python scripts/run_tasks.py --tasks hard --inits 0-49
    python scripts/run_tasks.py --tasks s5_red_left_white_right --faults slip --retries 2
    python scripts/run_tasks.py --tasks s6_red_mug_plate --inits 0-2 --video

汇总口径：
- 任务成功：Evaluator 的 Ground Truth（谓词 + 直立 + 已松手）。
- 技能成功率（Phase 1 关卡，点估计 ≥ 95%）：每次 pick / place 调用的真实效果，不是 Execution Success。
- 虚报完成：报告完成但 Ground Truth 失败；另统计“报告失败但 Ground Truth 成功”。
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

from evaluator.stats import rate                     # noqa: E402
from evaluator.tasks import DEV_INITS, TEST_INITS    # noqa: E402
from evaluator.tasks.dev import ALL_TASKS, DEV_TASKS, HARD_TASKS  # noqa: E402


def parse_inits(s: str) -> list[int]:
    if s == "dev":
        return list(DEV_INITS)
    if s == "test":
        return list(TEST_INITS)
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


MAX_CRASH_ROUNDS = 3


def invalid_record(task_id: str, init: int, error: str) -> dict:
    """运行器自身出错的回合（不是技能失败）：记为无效，保留原因。"""
    return {"episode_id": f"{task_id}-i{init:02d}", "task": task_id, "init": init, "invalid": True,
            "error": error, "steps": [], "faults": [], "fault_events": [], "reported_complete": False,
            "gt": {"success": None}}


def worker(job):
    task_id, inits, a = job
    from env.adapter import EnvironmentAdapter
    from evaluator.runner import run_episode
    task = ALL_TASKS[task_id]
    # 段错误时 faulthandler 把 Python 调用栈写进这个文件；每个回合开始前先写一行回合标识
    crash_dir = Path(a["out"]) / "crash"
    crash_dir.mkdir(parents=True, exist_ok=True)
    crash_log = open(crash_dir / f"{os.getpid()}.log", "a")
    faulthandler.enable(crash_log)
    ad = EnvironmentAdapter(task, render=a["video"], size=256)
    recs = []
    for init in inits:
        crash_log.write(f"episode {task_id} init {init}\n")
        crash_log.flush()
        frames = []

        def on_reset(adapter, frames=frames):
            if a["video"]:
                adapter.add_step_hook(lambda: frames.append(_frame(adapter)))
        t0 = time.time()
        try:
            rec = run_episode(ad, init, kind=a["kind"], fault_kinds=a["faults"],
                              fault_seed=init if a["faults"] else None, retries=a["retries"], on_reset=on_reset)
        except Exception:
            # 运行器自身的异常（不是技能失败）：记为无效回合并保留 traceback。
            # 不能让异常传回 Pool：无法序列化的异常会让 pool.map 永远卡住。
            rec = invalid_record(task_id, init, traceback.format_exc())
        rec["wall_time"] = round(time.time() - t0, 2)
        if a["video"]:
            _save(frames, Path(a["out"]) / "videos" / f"{rec['episode_id']}_{'ok' if rec['gt']['success'] else 'fail'}.mp4")
        recs.append(rec)
    ad.close()
    return recs


def _frame(adapter):
    import numpy as np
    raw = adapter._raw
    return np.concatenate([raw["agentview_image"][::-1], raw["robot0_eye_in_hand_image"][::-1]], axis=1)


def _save(frames, path):
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), format="FFMPEG", fps=20, codec="libx264", pixelformat="yuv420p")
    for f in frames[::2]:
        w.append_data(f)
    w.close()


def summarize(recs: list[dict]) -> str:
    lines = []
    valid = [r for r in recs if not r["invalid"]]
    by_task: dict[str, list] = {}
    for r in valid:
        by_task.setdefault(r["task"], []).append(r)
    lines.append("== 任务成功（Ground Truth）==")
    for t, rs in by_task.items():
        k = sum(bool(r["gt"]["success"]) for r in rs)
        pred_only = sum(r["gt"]["predicate_only_success"] for r in rs)
        coll = sum(bool(r["gt"]["collateral"]) for r in rs)
        lines.append(f"  {t:30} {rate(k, len(rs))}  仅谓词 {pred_only}  碰动其他物体 {coll}")
    k = sum(bool(r["gt"]["success"]) for r in valid)
    lines.append(f"  {'合计':30} {rate(k, len(valid))}；无效回合 {len(recs) - len(valid)}")

    lines.append("== 技能成功率（真实效果，关卡 ≥ 95%）==")
    for skill in ("pick", "place"):
        calls = [s for r in valid for s in r["steps"] if s["skill"] == skill]
        k = sum(bool(s["gt_effect"]) for s in calls)
        codes: dict[str, int] = {}
        for s in calls:
            if s["error_code"]:
                codes[s["error_code"]] = codes.get(s["error_code"], 0) + 1
        exec_ok_gt_fail = sum(s["execution_status"] == "completed" and not s["gt_effect"] for s in calls)
        exec_fail_gt_ok = sum(s["execution_status"] != "completed" and s["gt_effect"] for s in calls)
        lines.append(f"  {skill:6} {rate(k, len(calls))}  错误码 {codes}  "
                     f"执行成功但真实失败 {exec_ok_gt_fail}  执行失败但真实成功 {exec_fail_gt_ok}")

    rep = [r for r in valid if r["reported_complete"]]
    false_c = sum(not r["gt"]["success"] for r in rep)
    under = sum(bool(r["gt"]["success"]) and not r["reported_complete"] for r in valid)
    lines.append("== 报告与真实 ==")
    lines.append(f"  虚报完成率 {rate(false_c, len(valid))}；条件虚报率 {false_c}/{len(rep)}；"
                 f"报告失败但真实成功 {under}")
    if any(r["faults"] for r in valid):
        eff = sum(any(e.get("effective") for e in r["fault_events"]) for r in valid)
        lines.append(f"  故障生效 {eff}/{len(valid)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="dev", help="dev / hard / all / 逗号分隔的任务 ID")
    ap.add_argument("--inits", default="dev", help="dev / test / 如 0-9,12")
    ap.add_argument("--kind", default="oracle", choices=["oracle", "teleport"])
    ap.add_argument("--faults", default="", help="逗号分隔：slip,moved,skill_fail")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "runs" / time.strftime("%Y%m%d-%H%M%S")))
    a = ap.parse_args()
    sets = {"dev": DEV_TASKS, "hard": HARD_TASKS, "all": ALL_TASKS}
    tasks = list(sets[a.tasks]) if a.tasks in sets else a.tasks.split(",")
    unknown = [t for t in tasks if t not in ALL_TASKS]
    if unknown:
        ap.error(f"未知任务 {unknown}")
    inits = parse_inits(a.inits)
    opts = {"kind": a.kind, "faults": [f for f in a.faults.split(",") if f], "retries": a.retries,
            "video": a.video, "out": a.out}
    # 按 (任务, 初始状态分块) 并行；每个 worker 复用一个环境实例
    chunk = max(1, len(tasks) * len(inits) // max(1, a.workers))
    jobs = [(t, inits[i:i + chunk], opts) for t in tasks for i in range(0, len(inits), chunk)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs, pending, crashed_rounds = [], list(jobs), 0
    with open(out / "episodes.jsonl", "w") as f:
        # 偶发：NVIDIA EGL 驱动在多进程渲染时段错误（单独重跑不复现）。multiprocessing.Pool 会丢掉
        # 崩溃进程上的任务并永远等待；ProcessPoolExecutor 会报 BrokenProcessPool，这里把未完成的
        # 任务块重新提交，最多 MAX_CRASH_ROUNDS 轮。驱动崩溃与回合内容无关，重跑不影响统计。
        while pending and crashed_rounds <= MAX_CRASH_ROUNDS:
            failed = []
            with ProcessPoolExecutor(min(a.workers, len(pending)), mp_context=get_context("fork")) as ex:
                futs = {ex.submit(worker, j): j for j in pending}
                for fut in as_completed(futs):
                    try:
                        rs = fut.result()
                    except BrokenProcessPool:
                        failed.append(futs[fut])
                        continue
                    except Exception:             # worker 在回合循环外出错（如环境创建失败）：整块记为无效
                        t, ids, _ = futs[fut]
                        rs = [invalid_record(t, i, traceback.format_exc()) for i in ids]
                    recs += rs
                    for r in rs:                      # 边跑边写盘
                        f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
                    f.flush()
            if failed:
                crashed_rounds += 1
                print(f"[run_tasks] worker 进程崩溃，重跑 {len(failed)} 个任务块（第 {crashed_rounds} 轮）",
                      file=sys.stderr)
            pending = failed
    for t, ids, _ in pending:                         # 多轮仍崩溃：记为无效回合
        recs += [invalid_record(t, i, "worker crashed") for i in ids]
    crashes = []                                      # 只保留真的崩溃过的日志
    for log in sorted((out / "crash").glob("*.log")):
        text = log.read_text()
        if "Fatal Python error" in text:
            last_ep = [ln for ln in text.splitlines() if ln.startswith("episode ")][-1:]
            crashes.append((log.name, last_ep[0] if last_ep else "?"))
        else:
            log.unlink()
    for name, ep in crashes:
        print(f"[run_tasks] 崩溃日志 {out / 'crash' / name}：{ep}", file=sys.stderr)
    recs.sort(key=lambda r: (list(tasks).index(r["task"]), r["init"]))
    errors = [r for r in recs if r.get("error")]
    if errors:
        print(f"[run_tasks] {len(errors)} 个回合运行器异常，第一个：\n{errors[0]['error']}", file=sys.stderr)
    text = summarize(recs)
    if crashed_rounds:
        text += f"\n  worker 崩溃后重跑 {crashed_rounds} 轮；仍失败的回合 {sum(len(j[1]) for j in pending)}"
    (out / "summary.txt").write_text(text + f"\n\n参数：{vars(a)}\n")
    print(text)
    print(f"\n{len(recs)} 回合，耗时 {time.time() - t0:.0f} s；结果在 {out}")


if __name__ == "__main__":
    main()
