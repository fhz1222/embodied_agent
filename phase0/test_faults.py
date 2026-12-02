"""Phase 0 · 6.2 验证项：运行时故障注入。

两种物理故障（注入计划只有 Evaluator 知道，脚本技能不知道）：
  slip  —— 抓取后物体滑落：搬运途中把方块摩擦系数临时降到接近 0
  moved —— 执行中目标物体被挪动：夹爪到达方块上方后，把方块瞬移到别处

每种故障回答三个问题：
  1. 注入是否生效（读真实状态确认）
  2. 只用机器人自身状态（夹爪开度）能否发现失败 —— Agent 能拿到的信号
  3. 发现后重新观察位姿、重试（最多 2 次，与方案 4.4 的初始预算一致）能否恢复

用法：
    MUJOCO_GL=egl python phase0/test_faults.py --episodes 50 --video 2
"""

import argparse
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import robosuite as suite
from scipy.spatial.transform import Rotation as R

from pick_place import (DESCEND_SPEED, HOVER, LIFT, PLACE_CLEAR, SUCCESS_TILT,
                        SUCCESS_XY, SUCCESS_Z, Recorder, grasp_yaw)
from test_eef_control import Arm
from test_set_pose import CubeProbe

HOLDING_WIDTH = 0.010   # 夹爪开度 > 1 cm 视为夹着东西（方块约 4 cm，空抓约 1 mm）
MAX_RETRIES = 2


def gripper_width(obs):
    q = obs["robot0_gripper_qpos"]
    return float(q[0] - q[1])


# ---------------------------------------------------------------- 故障注入（Evaluator 侧）
class FaultInjector:
    """按计划在指定阶段 / 步数注入故障。技能代码只会调用 stage() 和 step()，不知道计划内容。"""

    def __init__(self, kind, env, probe, rng):
        self.kind, self.env, self.probe, self.rng = kind, env, probe, rng
        self.stage_name, self.steps_in_stage = None, 0
        self.fired, self.restore_at = False, None
        # MuJoCo 取接触双方摩擦系数的较大值，所以方块和手指都要降
        m = env.sim.model
        fingers = [m.geom_name2id(n) for n in env.robots[0].gripper["right"].contact_geoms]
        self.slip_geoms = list(probe.geoms) + fingers
        self.friction0 = m.geom_friction[self.slip_geoms].copy()
        self.trigger_step = int(rng.integers(3, 10))  # 搬运阶段第几步触发
        self.log = {}

    def stage(self, name):
        self.stage_name, self.steps_in_stage = name, 0
        if self.kind == "moved" and name == "pick_descend" and not self.fired:
            self._move_object()

    def step(self):
        self.steps_in_stage += 1
        if (self.kind == "slip" and not self.fired and self.stage_name == "transport"
                and self.steps_in_stage == self.trigger_step):
            self.env.sim.model.geom_friction[self.slip_geoms] = [0.001, 0.0, 0.0]
            self.fired, self.restore_at = True, 20
            self.log["z_at_fire_mm"] = (self.probe.pos()[2] - self.probe.rest_z) * 1000
        if self.restore_at is not None:
            self.restore_at -= 1
            if self.restore_at == 0:  # 掉下去之后恢复摩擦，后续重抓用正常物理
                self.env.sim.model.geom_friction[self.slip_geoms] = self.friction0
                self.restore_at = None

    def _move_object(self):
        old = self.probe.pos()
        for _ in range(20):
            new = np.array([self.rng.uniform(-0.15, 0.15), self.rng.uniform(-0.2, 0.2), self.probe.rest_z])
            if np.linalg.norm(new[:2] - old[:2]) > 0.08:
                break
        self.probe.set_pose(new, yaw=self.rng.uniform(-np.pi, np.pi))
        deepest, touches_robot = self.probe.contacts()  # 瞬移后的合理性校验
        self.fired = True
        self.log["moved_mm"] = float(np.linalg.norm(new[:2] - old[:2])) * 1000
        self.log["placement_ok"] = deepest > -0.001 and not touches_robot


class NoFault:
    fired, log = False, {}

    def stage(self, name):
        pass

    def step(self):
        pass


# ---------------------------------------------------------------- 脚本技能（Oracle-assisted）
class Skills:
    def __init__(self, env, arm, probe, down, injector, record):
        self.env, self.arm, self.probe, self.down = env, arm, probe, down
        self.inj, self.record = injector, record
        self.rot = down

    def _on_step(self, obs):
        self.inj.step()
        self.record(obs)

    def _go(self, pos, grip, **kw):
        _, _, _, obs = self.arm.go(pos, self.rot, grip=grip, max_steps=150,
                                   on_step=self._on_step, **kw)
        return obs

    def _hold(self, pos, grip, n):
        obs = None
        for _ in range(n):
            obs, *_ = self.env.step(self.arm.action(pos, self.rot, grip))
            self._on_step(obs)
        return obs

    def observe(self):
        """Oracle 观测：读真实位姿（脚本技能的特权）。"""
        q = self.env.sim.data.get_joint_qpos(self.probe.joint)
        return self.probe.pos(), q[3:].copy()

    def pick(self, cube_pos, cube_quat):
        """返回执行后的夹爪开度；是否夹住由调用方根据开度判断（Agent 也能拿到这个信号）。"""
        cur_yaw = (self.arm.rot() * self.down.inv()).as_euler("xyz")[2]
        self.rot = R.from_euler("z", grasp_yaw(cube_quat, cur_yaw)) * self.down
        self.inj.stage("pick_hover")
        self._go(cube_pos + [0, 0, HOVER], -1.0)
        self.inj.stage("pick_descend")
        self._go(cube_pos, -1.0, max_step=DESCEND_SPEED)   # 注意：用的是调用时传入的位姿
        self.inj.stage("pick_close")
        self._hold(cube_pos, 1.0, 15)
        self.inj.stage("pick_lift")
        obs = self._go(cube_pos + [0, 0, LIFT], 1.0)
        return gripper_width(obs)

    def place(self, goal):
        center = goal + [0, 0, PLACE_CLEAR]
        self.inj.stage("transport")
        obs = self._go(center + [0, 0, LIFT], 1.0)
        if gripper_width(obs) < HOLDING_WIDTH:
            return False                                   # 途中丢了，Agent 侧可见
        self.inj.stage("place_descend")
        self._go(center, 1.0, max_step=DESCEND_SPEED)
        self.inj.stage("place_release")
        self._hold(center, -1.0, 15)
        self.inj.stage("place_retreat")
        self._go(center + [0, 0, HOVER], -1.0)
        self._hold(self.arm.pos(), -1.0, 10)
        return True


# ---------------------------------------------------------------- 一个回合
def run_episode(env, kind, rng, recover, record):
    env.reset()
    arm, probe = Arm(env), CubeProbe(env)
    down = arm.rot()
    inj = FaultInjector(kind, env, probe, rng) if kind != "none" else NoFault()
    sk = Skills(env, arm, probe, down, inj, record)

    start = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), probe.rest_z])
    while True:
        goal = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2), probe.rest_z])
        if np.linalg.norm(goal[:2] - start[:2]) > 0.10:
            break
    probe.set_pose(start, yaw=rng.uniform(-np.pi, np.pi))
    sk._hold(arm.pos(), -1.0, 10)

    detected, attempts = [], 0
    pos, quat = sk.observe()
    while True:
        attempts += 1
        width = sk.pick(pos, quat)
        holding_truth = probe.pos()[2] - probe.rest_z > 0.05
        if width < HOLDING_WIDTH:
            detected.append(("pick", holding_truth))
        elif sk.place(goal):
            break
        else:
            detected.append(("transport", probe.pos()[2] - probe.rest_z > 0.05))
        if not recover or attempts > MAX_RETRIES:
            break
        pos, quat = sk.observe()          # 重新观察后重试

    # Evaluator：真实状态判定
    p = probe.pos()
    xy_err = float(np.linalg.norm(p[:2] - goal[:2]))
    success = (xy_err < SUCCESS_XY and abs(p[2] - probe.rest_z) < SUCCESS_Z
               and probe.tilt_deg() < SUCCESS_TILT and not probe.contacts()[1])
    return {
        "success": success, "fired": inj.fired, "attempts": attempts,
        "detected": detected, "log": inj.log,
    }


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=int, default=2)
    parser.add_argument("--outdir", default="phase0/outputs/faults")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def make(render):
        return suite.make(
            "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=render,
            use_camera_obs=render, camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=256, camera_widths=256, control_freq=20, horizon=100000,
            seed=args.seed, hard_reset=True,
        )
    env_video, env_fast = make(True), make(False)

    for kind in ["slip", "moved"]:
        for recover in [False, True]:
            # 同一故障下“不恢复 / 恢复”用相同的随机种子 = 配对回合
            rng = np.random.default_rng(args.seed + (0 if kind == "slip" else 1000))
            tag = f"{kind}_{'recover' if recover else 'norecover'}"
            res = []
            for ep in range(args.episodes):
                render = ep < args.video
                rec = Recorder(render)
                r = run_episode(env_video if render else env_fast, kind, rng, recover, rec)
                res.append(r)
                if render:
                    name = f"{tag}_ep{ep}_{'ok' if r['success'] else 'fail'}.mp4"
                    w = imageio.get_writer(str(outdir / name), format="FFMPEG", fps=20,
                                           codec="libx264", pixelformat="yuv420p")
                    for f in rec.frames:
                        w.append_data(f)
                    w.close()

            n = len(res)
            fired = sum(r["fired"] for r in res)
            det = sum(bool(r["detected"]) for r in res)
            # 误报：开度判断“没夹住”，但真实状态是夹住了
            false_alarm = sum(1 for r in res for _, truth in r["detected"] if truth)
            k = sum(r["success"] for r in res)
            lo, hi = wilson(k, n)
            print(f"\n== {tag} ==")
            print(f"  故障生效 {fired}/{n}；夹爪开度发现失败 {det}/{n}；开度误报 {false_alarm}")
            print(f"  最终成功 {k}/{n} = {k / n:.0%}  Wilson 95% [{lo:.0%}, {hi:.0%}]")
            print(f"  尝试次数分布 {dict(sorted(Counter(r['attempts'] for r in res).items()))}")
            print(f"  发现阶段 {dict(Counter(s for r in res for s, _ in r['detected']))}")
            if kind == "moved":
                ok = sum(r["log"].get("placement_ok", False) for r in res)
                print(f"  瞬移位置合理 {ok}/{n}")
            else:
                z = [r["log"]["z_at_fire_mm"] for r in res if "z_at_fire_mm" in r["log"]]
                if z:
                    print(f"  触发时方块离桌面 {np.min(z):.0f}～{np.max(z):.0f} mm")

    print(f"\n视频在 {outdir}/")


if __name__ == "__main__":
    main()
