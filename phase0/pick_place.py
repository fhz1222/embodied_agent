"""Phase 0 · 8.1：用脚本完成单物体抓放，并统计成功率。

这是 Oracle-assisted 脚本技能的雏形：抓取用到了方块的真实位姿（仿真特权信息）。

每个回合：
  1. 用瞬移把方块放到桌面随机位置、随机朝向（复用 test_set_pose 的校验）
  2. 随机选一个放置目标（与起点至少相距 10 cm）
  3. 脚本执行：张开 → 移到方块上方并对齐朝向 → 下降 → 闭合 → 抬起
              → 移到目标上方 → 下降 → 张开 → 抬起
  4. 由真实状态判定成败，并记录失败发生在哪个阶段

用法：
    MUJOCO_GL=egl python phase0/pick_place.py --episodes 100 --video 3
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import robosuite as suite
from scipy.spatial.transform import Rotation as R

from test_eef_control import Arm
from test_set_pose import CubeProbe

HOVER = 0.12          # 方块上方悬停高度（相对方块中心）
GRASP_DZ = 0.0        # 抓取时末端相对方块中心的高度偏移
LIFT = 0.15
PLACE_CLEAR = 0.005   # 放置时方块底面离桌面的余量
DESCEND_SPEED = 0.01  # 下降限速，每步 1 cm

# 成功判定（Evaluator 规则）
SUCCESS_XY = 0.02     # 2 cm
SUCCESS_Z = 0.005
SUCCESS_TILT = 10.0


class Recorder:
    def __init__(self, enabled):
        self.enabled, self.frames = enabled, []

    def __call__(self, obs):
        if self.enabled:
            self.frames.append(np.concatenate(
                [obs["agentview_image"][::-1], obs["robot0_eye_in_hand_image"][::-1]], axis=1))


def grasp_yaw(cube_quat_wxyz, current_yaw):
    """方块绕 z 有 90° 对称，选离当前夹爪朝向最近的抓取角，避免多转。"""
    cube_yaw = R.from_quat(np.roll(cube_quat_wxyz, -1)).as_euler("xyz")[2]
    candidates = cube_yaw + np.arange(-2, 3) * np.pi / 2
    return candidates[np.argmin(np.abs(candidates - current_yaw))]


def run_episode(env, arm, probe, down, rng, record):
    """返回 (是否成功, 失败阶段, 指标字典)。"""
    sim = env.sim

    def go(pos, rot, grip, **kw):
        _, _, _, obs = arm.go(pos, rot, grip=grip, max_steps=kw.pop("max_steps", 150),
                              on_step=record, **kw)
        return obs

    def hold(pos, rot, grip, n):
        for _ in range(n):
            obs, *_ = env.step(arm.action(pos, rot, grip))
            record(obs)

    # ---- 1. 初始状态与目标 ----
    start = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), probe.rest_z])
    while True:
        goal = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), probe.rest_z])
        if np.linalg.norm(goal[:2] - start[:2]) > 0.10:
            break
    probe.set_pose(start, yaw=rng.uniform(-np.pi, np.pi))
    hold(arm.pos(), down, -1.0, 10)  # 等方块稳定

    # ---- 2. Pick（使用真实位姿 = Oracle 特权信息）----
    cube = probe.pos()
    cur_yaw = (arm.rot() * down.inv()).as_euler("xyz")[2]
    yaw = grasp_yaw(sim.data.get_joint_qpos(probe.joint)[3:], cur_yaw)
    rot = R.from_euler("z", yaw) * down

    go(cube + [0, 0, HOVER], rot, -1.0)
    go(cube + [0, 0, GRASP_DZ], rot, -1.0, max_step=DESCEND_SPEED)
    hold(cube + [0, 0, GRASP_DZ], rot, 1.0, 15)  # 闭合
    go(cube + [0, 0, LIFT], rot, 1.0)

    lifted = probe.pos()[2] - probe.rest_z
    if lifted < 0.05:
        return False, "grasp", {"lifted_mm": lifted * 1000}

    # ---- 3. Place ----
    place_center = goal + [0, 0, PLACE_CLEAR]
    go(place_center + [0, 0, LIFT], rot, 1.0)
    if probe.pos()[2] - probe.rest_z < 0.05:
        return False, "transport", {}
    go(place_center, rot, 1.0, max_step=DESCEND_SPEED)
    hold(place_center, rot, -1.0, 15)  # 张开
    go(place_center + [0, 0, HOVER], rot, -1.0)
    hold(arm.pos(), rot, -1.0, 10)     # 让方块稳定

    # ---- 4. Evaluator：真实状态判定 ----
    p = probe.pos()
    xy_err = float(np.linalg.norm(p[:2] - goal[:2]))
    z_err = float(p[2] - probe.rest_z)
    tilt = probe.tilt_deg()
    _, touches_robot = probe.contacts()
    m = {"xy_err_mm": xy_err * 1000, "z_err_mm": z_err * 1000, "tilt_deg": tilt}
    if touches_robot:
        return False, "release", m
    if xy_err > SUCCESS_XY or abs(z_err) > SUCCESS_Z or tilt > SUCCESS_TILT:
        return False, "place", m
    return True, None, m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=int, default=3, help="录制前几个回合")
    parser.add_argument("--outdir", default="phase0/outputs/pick_place")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    def make(render):
        return suite.make(
            "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=render,
            use_camera_obs=render, camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=256, camera_widths=256, control_freq=20, horizon=100000,
            seed=args.seed,
        )

    results, t0 = [], time.time()
    env_video, env_fast = make(True), make(False)
    for ep in range(args.episodes):
        render = ep < args.video
        env = env_video if render else env_fast
        env.reset()
        arm, probe = Arm(env), CubeProbe(env)
        down = arm.rot()
        rec = Recorder(render)
        ok, stage, m = run_episode(env, arm, probe, down, rng, rec)
        results.append((ok, stage, m))
        print(f"  ep {ep:03d}: {'OK  ' if ok else 'FAIL'} {stage or '':10s} "
              + " ".join(f"{k}={v:.1f}" for k, v in m.items()))
        if render:
            w = imageio.get_writer(str(outdir / f"ep{ep:03d}_{'ok' if ok else stage}.mp4"),
                                   format="FFMPEG", fps=20, codec="libx264", pixelformat="yuv420p")
            for f in rec.frames:
                w.append_data(f)
            w.close()

    n = len(results)
    k = sum(ok for ok, _, _ in results)
    # Wilson 95% 区间
    z, phat = 1.96, k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    print(f"\n成功 {k}/{n} = {phat:.1%}，Wilson 95% 区间 [{center - half:.1%}, {center + half:.1%}]")
    print("失败阶段：", dict(Counter(s for ok, s, _ in results if not ok)) or "无")
    xy = [m["xy_err_mm"] for ok, _, m in results if ok]
    if xy:
        print(f"成功回合放置误差：平均 {np.mean(xy):.1f} mm，最大 {np.max(xy):.1f} mm")
    print(f"耗时 {time.time() - t0:.0f} s，视频在 {outdir}/")


if __name__ == "__main__":
    main()
