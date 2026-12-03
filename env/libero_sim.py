"""LIBERO 仿真封装（特权层：只有 Environment Adapter、Oracle 技能和 Evaluator 使用）。

把 Phase 0 的硬性要求写进代码：
- 自定义任务：复制场景 BDDL，只改目标和语言，因此可以直接复用官方初始状态。
- 每次 reset 后 LIBERO 会重建模型：本类不缓存 sim / model，每次都从 self.raw.env 取。
- 官方初始状态未经物理稳定：set_init_state 之后先空跑 SETTLE_STEPS 步。
- horizon 设得足够大，并设 ignore_done=True（默认 1000 步后会拒绝执行动作）。
"""

from __future__ import annotations

import os
import pickle
import zipfile
from pathlib import Path

import numpy as np

SETTLE_STEPS = 20
CACHE = Path(os.environ.get("EA_CACHE", Path.home() / ".cache" / "embodied_agent"))


def _libero():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


def base_task(suite: str, index: int):
    benchmark, get_libero_path, _ = _libero()
    task = benchmark.get_benchmark_dict()[suite]().get_task(index)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    init = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    return bddl, init


def load_init_states(path: Path) -> np.ndarray:
    """.pruned_init 是 torch.save 格式，但内容是 numpy 数组，不需要 torch 也能读。"""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return pickle.loads(z.read(name))


def _replace_block(text: str, head: str, new: str) -> str:
    """把 “(head ...)” 整块（括号配对）替换为 new。"""
    start = text.index(head)
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return text[:start] + new + text[i + 1:]
    raise ValueError(f"BDDL 中 {head} 括号不配对")


def write_custom_bddl(base: Path, task_id: str, language: str, goal: str) -> Path:
    text = base.read_text()
    text = _replace_block(text, "(:language", f"(:language {language})")
    text = _replace_block(text, "(:goal", f"(:goal\n    {goal}\n  )")
    out = CACHE / "bddl" / f"{task_id}.bddl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_text() != text:
        # 同一任务的多个 worker 会同时走到这里：先写临时文件再原子替换，别的进程不会读到半个文件
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, out)
    return out


class LiberoSim:
    def __init__(self, task, render: bool = True, size: int = 256):
        _, _, OffScreenRenderEnv = _libero()
        bddl, init = base_task(task.scene.base_suite, task.scene.base_task)
        self.bddl = write_custom_bddl(bddl, task.task_id, task.instruction, task.bddl_goal())
        self.init_states = load_init_states(init)
        self.render = render
        self.raw = OffScreenRenderEnv(
            bddl_file_name=str(self.bddl), camera_heights=size, camera_widths=size,
            use_camera_obs=render, horizon=10_000_000, ignore_done=True,
        )

    # 每次都重新取：reset 后旧引用作废
    @property
    def env(self):
        return self.raw.env

    @property
    def sim(self):
        return self.raw.env.sim

    def reset(self, init_id: int) -> dict:
        self.raw.reset()
        obs = self.raw.set_init_state(self.init_states[init_id])
        hold = np.zeros(self.env.action_dim)
        hold[-1] = -1.0                      # 夹爪张开；OSC delta 为 0 即保持当前位姿
        for _ in range(SETTLE_STEPS):
            obs, *_ = self.raw.step(hold)
        return obs

    def step(self, action: np.ndarray) -> dict:
        obs, *_ = self.raw.step(action)
        return obs

    def close(self):
        try:
            self.raw.close()
        except Exception:
            pass
