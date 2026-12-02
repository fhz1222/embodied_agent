"""Phase 0 · 6.2 剩余三项：连续执行多个技能、自定义任务目标、固定初始状态可重复。

任务：“把红色方块放到左边区域，再把蓝色方块放到右边区域”（SortCubes 场景）。
技能序列：pick(red_cube) → place(left_zone) → pick(blue_cube) → place(right_zone)，
不做重试，统计原始成功率和失败分布。

可重复性：
  R1 同一种子、两个独立环境实例，逐回合比较最终仿真状态
  R2 按回合种子新建环境能否逐位复现；对照：保存 XML + 仿真状态后重放
  R3 开 / 关渲染（相机观测）是否影响物理结果

用法：
    MUJOCO_GL=egl python phase0/test_multi_task.py --episodes 100 --video 3
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation as R

from pick_place import DESCEND_SPEED, HOVER, LIFT, PLACE_CLEAR, Recorder, grasp_yaw
from sort_env import ZONES, ObjProbe, SortCubes, check_task
from test_eef_control import Arm
from test_faults import HOLDING_WIDTH, gripper_width, wilson

GOALS = {"red_cube": "left_zone", "blue_cube": "right_zone"}


def make_env(render, seed):
    return SortCubes(
        has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render,
        camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=256,
        camera_widths=256, control_freq=20, horizon=100000, seed=seed, hard_reset=True,
    )


class Skills:
    """Oracle-assisted 脚本技能：符号化参数（物体名 / 区域名），内部读真实位姿。"""

    def __init__(self, env, record):
        self.env, self.record = env, record
        self.arm = Arm(env)
        self.down = self.arm.rot()
        self.rot = self.down
        self.width = gripper_width(env._get_observations())

    def _go(self, pos, grip, **kw):
        _, _, _, obs = self.arm.go(pos, self.rot, grip=grip, max_steps=150, on_step=self.record, **kw)
        self.width = gripper_width(obs)

    def _hold(self, pos, grip, n):
        for _ in range(n):
            obs, *_ = self.env.step(self.arm.action(pos, self.rot, grip))
            self.record(obs)
        self.width = gripper_width(obs)

    def pick(self, obj):
        probe = ObjProbe(self.env, obj)
        p = probe.pos()
        cur_yaw = (self.arm.rot() * self.down.inv()).as_euler("xyz")[2]
        self.rot = R.from_euler("z", grasp_yaw(probe.quat_wxyz(), cur_yaw)) * self.down
        self._go(p + [0, 0, HOVER], -1.0)
        self._go(p, -1.0, max_step=DESCEND_SPEED)
        self._hold(p, 1.0, 15)
        self._go(p + [0, 0, LIFT], 1.0)
        return "completed" if self.width > HOLDING_WIDTH else "failed"   # Agent 可见的信号

    def place(self, zone, obj):
        """obj 只用来算放置高度（物体尺寸），不读它的位置。"""
        rest_z = ObjProbe(self.env, obj).rest_z
        center = np.array([*ZONES[zone]["center"], rest_z + PLACE_CLEAR])
        self._go(center + [0, 0, LIFT], 1.0)
        if self.width < HOLDING_WIDTH:
            return "failed"
        self._go(center, 1.0, max_step=DESCEND_SPEED)
        self._hold(center, -1.0, 15)
        self._go(center + [0, 0, HOVER], -1.0)
        self._hold(self.arm.pos(), -1.0, 10)
        return "completed"


def run_task(env, record=lambda obs: None):
    """在当前已 reset 的环境上执行整个任务；返回 (技能结果列表, 子目标结果)。"""
    sk = Skills(env, record)
    log = []
    for obj, zone in GOALS.items():
        r = sk.pick(obj)
        log.append((f"pick({obj})", r))
        if r != "completed":
            break
        r = sk.place(zone, obj)
        log.append((f"place({zone})", r))
        if r != "completed":
            break
    return log, check_task(env, GOALS)


def final_state(env):
    return env.sim.get_state().flatten().copy()


def classify(log, goals_ok):
    if all(goals_ok.values()):
        return "success"
    failed = [s for s, r in log if r != "completed"]
    if failed:
        return f"skill_failed:{failed[0]}"
    bad = [o for o, ok in goals_ok.items() if not ok]
    return f"all_skills_ok_but_goal_missed:{','.join(bad)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=int, default=3)
    parser.add_argument("--outdir", default="phase0/outputs/multi_task")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- 连续技能 + 自定义目标 ----------------
    print("== 两方块分拣：pick → place → pick → place ==")
    # 每个回合用“基础种子 + 回合号”新建环境：任意配置下第 ep 回合的初始状态都相同（配对回合）
    outcomes, t0 = [], time.time()
    for ep in range(args.episodes):
        render = ep < args.video
        e = make_env(render, args.seed + ep)
        e.reset()
        rec = Recorder(render)
        log, goals_ok = run_task(e, rec)
        c = classify(log, goals_ok)
        outcomes.append(c)
        if c != "success":
            print(f"  ep {ep:03d}: {c}  {log}")
        if render:
            w = imageio.get_writer(str(outdir / f"ep{ep:03d}_{c.split(':')[0]}.mp4"), format="FFMPEG",
                                   fps=20, codec="libx264", pixelformat="yuv420p")
            for f in rec.frames:
                w.append_data(f)
            w.close()
        e.close()

    n, k = len(outcomes), outcomes.count("success")
    lo, hi = wilson(k, n)
    print(f"  任务成功 {k}/{n} = {k / n:.0%}  Wilson 95% [{lo:.0%}, {hi:.0%}]，耗时 {time.time() - t0:.0f} s")
    print(f"  结果分布 {dict(Counter(outcomes))}")

    # ---------------- R1：同种子、两个独立实例，连续多个回合 ----------------
    print("\n== R1 同一种子、两个独立环境实例，连续 5 个回合 ==")
    ea, eb = make_env(False, 123), make_env(False, 123)
    diffs = []
    for _ in range(5):
        ea.reset(); eb.reset()
        init_same = np.array_equal(final_state(ea), final_state(eb))
        run_task(ea); run_task(eb)
        diffs.append((init_same, float(np.abs(final_state(ea) - final_state(eb)).max())))
    print(f"  初始状态逐位相同 {[d[0] for d in diffs]}；最终状态最大差异 {[d[1] for d in diffs]}")

    # ---------------- R2：按回合种子重建 vs 保存状态重放 ----------------
    print("\n== R2a 按回合种子新建环境，重复运行 ==")
    for ep_seed in (args.seed + 3, args.seed + 42, args.seed + 77):
        finals = []
        for _ in range(2):
            e = make_env(False, ep_seed); e.reset(); run_task(e); finals.append(final_state(e)); e.close()
        print(f"  种子 {ep_seed}：两次最终状态最大差异 {float(np.abs(finals[0] - finals[1]).max())}")

    print("\n== R2b 对照：保存 XML + 仿真状态后，在其他种子的实例里重放 ==")
    e = make_env(False, args.seed); e.reset()
    xml, state = e.sim.model.get_xml(), final_state(e)
    run_task(e); orig = final_state(e)
    for other in (999, 1000):
        r = make_env(False, other); r.reset()
        r.reset_from_xml_string(xml); r.sim.reset()
        r.sim.set_state_from_flattened(state); r.sim.forward()
        same_init = np.array_equal(final_state(r), state)
        run_task(r)
        print(f"  重放实例种子 {other}：初始状态一致 {same_init}，与原回合最终状态最大差异 "
              f"{float(np.abs(final_state(r) - orig).max()):.2e}")

    # ---------------- R3：渲染是否影响物理 ----------------
    print("\n== R3 开 / 关渲染是否影响物理 ==")
    er, en = make_env(True, 7), make_env(False, 7)
    er.reset(); en.reset()
    run_task(er); run_task(en)
    print(f"  最终状态最大差异 {float(np.abs(final_state(er) - final_state(en)).max()):.2e}")

    print(f"\n视频在 {outdir}/")


if __name__ == "__main__":
    main()
