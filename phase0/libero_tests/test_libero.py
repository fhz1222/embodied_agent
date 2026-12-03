"""Phase 0 · 在 LIBERO 上逐项验证 6.2（在 conda 环境 `libero` 中运行）。

任务：libero_10 第 0 个任务 “put both the alphabet soup and the tomato sauce in the basket”。

  A. 运行时设置物体位姿：把汤罐瞬移到桌面随机位置，等待稳定后检查
  B. 连续技能：脚本 pick(汤罐) → place(篮子) → pick(番茄酱) → place(篮子)，
     在官方 50 个固定初始状态上统计，成败由 LIBERO 自带的谓词判定
  C. 故障注入：搬运途中让物体滑落，夹爪开度能否发现，重试能否恢复
  D. 可重复性：同一初始状态、不同种子的环境实例，动作相同，结果是否逐位一致
  E. 自定义任务：改写 BDDL 目标为“把奶油奶酪放进篮子”，能否加载和判定

用法：
    conda activate libero
    MUJOCO_GL=egl python phase0/libero_tests/test_libero.py --episodes 50
"""

import argparse
import os
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # phase0/

from libero.libero import benchmark, get_libero_path          # noqa: E402
from libero.libero.envs import OffScreenRenderEnv             # noqa: E402
from libero_smoke import load_init_states                      # noqa: E402
from test_eef_control import Arm                              # noqa: E402

HOLDING_WIDTH = 0.010
HOVER, LIFT, DESCEND = 0.12, 0.20, 0.01
OUT = Path("phase0/outputs/libero")


# ---------------------------------------------------------------- 环境与特权读写
def make_env(bddl, render=True, size=256):
    return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size,
                              use_camera_obs=render, horizon=100000, ignore_done=True)


def task_bddl(task):
    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


class Obj:
    """LIBERO 物体的特权读写（脚本技能 / Evaluator 用）。"""

    def __init__(self, env, name):
        e = env.env
        self.e, self.sim, self.name = e, e.sim, name
        self.mobj = e.objects_dict[name]
        self.joint = self.mobj.joints[-1]
        self.body = e.obj_body_id[name]
        self.geoms = {i for i in range(self.sim.model.ngeom) if self.sim.model.geom_bodyid[i] == self.body
                      or self.sim.model.body_parentid[self.sim.model.geom_bodyid[i]] == self.body}
        # 物体局部坐标系里“当前朝上”的那根轴（LIBERO 模型的局部 z 不一定朝上）
        self.up_local = self.sim.data.body_xmat[self.body].reshape(3, 3).T @ np.array([0, 0, 1.0])

    def pos(self):
        return self.sim.data.body_xpos[self.body].copy()

    def set_pose(self, pos, quat_wxyz):
        self.sim.data.set_joint_qpos(self.joint, np.concatenate([pos, quat_wxyz]))
        self.sim.data.set_joint_qvel(self.joint, np.zeros(6))
        self.sim.forward()

    def tilt_deg(self):
        """创建本对象时朝上的那根轴，现在偏离竖直方向多少度。"""
        up = self.sim.data.body_xmat[self.body].reshape(3, 3) @ self.up_local
        return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))

    def penetration(self):
        """与其他物体的最深穿插距离（负数表示穿插）。"""
        deepest = 0.0
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            if (c.geom1 in self.geoms) != (c.geom2 in self.geoms):
                deepest = min(deepest, c.dist)
        return deepest


def gripper_width(obs):
    q = obs["robot0_gripper_qpos"]
    return float(q[0] - q[1])


def hold_action(arm, grip=-1.0):
    return arm.action(arm.pos(), arm.rot(), grip)


# ---------------------------------------------------------------- 脚本技能
class Skills:
    def __init__(self, env, record=None, on_step=None):
        self.env, self.arm = env, Arm(env.env)
        self.down = self.arm.rot()
        self.record = record or (lambda o: None)
        self.hook = on_step or (lambda: None)
        self.width = None

    def _cb(self, obs):
        self.hook()
        self.record(obs)

    def _go(self, pos, grip, **kw):
        _, _, _, obs = self.arm.go(pos, self.down, grip=grip, max_steps=200, on_step=self._cb, **kw)
        self.width = gripper_width(obs)

    def _hold(self, pos, grip, n):
        for _ in range(n):
            obs, *_ = self.env.step(self.arm.action(pos, self.down, grip))
            self._cb(obs)
        self.width = gripper_width(obs)

    def pick(self, name):
        o = Obj(self.env, name)
        p = o.pos()
        self._go(p + [0, 0, HOVER], -1.0)
        self._go(p, -1.0, max_step=DESCEND)
        self._hold(p, 1.0, 20)
        self._go(p + [0, 0, LIFT], 1.0)
        return self.width > HOLDING_WIDTH

    def place_in(self, container, name):
        c, o = Obj(self.env, container), Obj(self.env, name)
        rim = c.pos()[2] + c.mobj.top_offset[2]
        drop = np.array([*c.pos()[:2], rim - o.mobj.bottom_offset[2] + 0.03])
        self._go(drop + [0, 0, 0.08], 1.0)
        if self.width < HOLDING_WIDTH:
            return False
        self._go(drop, 1.0, max_step=DESCEND)
        self._hold(drop, -1.0, 15)
        self._go(drop + [0, 0, HOVER], -1.0)
        self._hold(self.arm.pos(), -1.0, 15)
        return True


def settle(env, n=20):
    arm = Arm(env.env)
    for _ in range(n):
        obs, *_ = env.step(hold_action(arm))
    return obs


def reset_to(env, init_state):
    env.reset()
    return env.set_init_state(init_state)


def run_task(env, plan, retries=0, record=None, on_step=None):
    """plan = [(物体, 容器), ...]；失败时可重试（重新读位姿）。返回技能日志。"""
    sk = Skills(env, record, on_step)
    log = []
    for name, container in plan:
        for attempt in range(retries + 1):
            ok = sk.pick(name)
            log.append((f"pick({name})", ok))
            if ok:
                ok = sk.place_in(container, name)
                log.append((f"place({container})", ok))
            if ok:
                break
    return log


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save_video(frames, path):
    w = imageio.get_writer(str(path), format="FFMPEG", fps=20, codec="libx264", pixelformat="yuv420p")
    for f in frames:
        w.append_data(f)
    w.close()


def recorder(frames):
    return lambda obs: frames.append(np.concatenate(
        [obs["agentview_image"][::-1], obs["robot0_eye_in_hand_image"][::-1]], axis=1))


# ---------------------------------------------------------------- 测试
def test_set_pose(env, init, rng, n=20):
    print("\n== A. 运行时设置物体位姿（汤罐）==")
    ok, rejected = 0, 0
    for _ in range(n):
        reset_to(env, init[0])
        settle(env)            # 官方初始状态未稳定：物体会陷进桌面数毫米，先空跑 1 秒
        o = Obj(env, "alphabet_soup_1")
        z0 = o.pos()[2]
        q0 = env.env.sim.data.get_joint_qpos(o.joint)[3:].copy()      # LIBERO 物体默认朝向不是单位四元数
        target = np.array([rng.uniform(-0.15, 0.05), rng.uniform(-0.25, -0.05), z0])
        yaw = rng.uniform(-np.pi, np.pi)
        o.set_pose(target, quat_mul([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], q0))
        if o.penetration() < -0.001:                                    # 合理性校验：与其他物体穿插
            rejected += 1
            continue
        obs = settle(env)
        p = o.pos()
        xy, dz, tilt = np.linalg.norm(p[:2] - target[:2]) * 1000, (p[2] - z0) * 1000, o.tilt_deg()
        good = xy < 5 and abs(dz) < 3 and tilt < 5 and np.allclose(obs["alphabet_soup_1_pos"], p, atol=1e-6)
        ok += good
        if not good:
            print(f"  未通过：xy {xy:.1f} mm, dz {dz:.1f} mm, tilt {tilt:.1f}°")
    print(f"  {n} 次瞬移：校验拒绝（与其他物体穿插）{rejected} 次；其余 {n - rejected} 次中通过 {ok} 次"
          f"（位置误差 < 5 mm、高度变化 < 3 mm、倾斜 < 5°、观测同步）")


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def test_task(task, init, episodes, video):
    print(f"\n== B. 连续技能：{task.language} ==")
    plan = [("alphabet_soup_1", "basket_1"), ("tomato_sauce_1", "basket_1")]
    env_fast = make_env(task_bddl(task), render=False)
    env_vid = make_env(task_bddl(task), render=True)
    k, fails, t0 = 0, [], time.time()
    for ep in range(episodes):
        env = env_vid if ep < video else env_fast
        reset_to(env, init[ep % len(init)])
        frames = []
        log = run_task(env, plan, record=recorder(frames) if ep < video else None)
        ok = env.check_success()
        k += ok
        if not ok:
            fails.append((ep, log))
            print(f"  init {ep:02d}: FAIL {log}")
        if ep < video:
            save_video(frames, OUT / f"task_init{ep:02d}_{'ok' if ok else 'fail'}.mp4")
    lo, hi = wilson(k, episodes)
    print(f"  LIBERO 判定成功 {k}/{episodes} = {k / episodes:.0%}  Wilson 95% [{lo:.0%}, {hi:.0%}]，"
          f"耗时 {time.time() - t0:.0f} s")
    return env_fast


def test_fault(env, init, rng, n=20):
    print("\n== C. 故障注入：搬运途中滑落 ==")
    plan = [("alphabet_soup_1", "basket_1")]
    for retries in (0, 2):
        k, detected = 0, 0
        for ep in range(n):
            reset_to(env, init[ep])
            # LIBERO 每次 reset 都重建模型：必须在 reset 之后重新取 model，否则改的是旧模型
            m = env.env.sim.model
            gripper_geoms = [m.geom_name2id(g) for g in env.env.robots[0].gripper.contact_geoms]
            o = Obj(env, "alphabet_soup_1")
            geoms = list(o.geoms) + gripper_geoms
            f0 = m.geom_friction[geoms].copy()
            state = {"lifted": 0, "fired": False, "restore": None}

            def hook():
                lifted = o.pos()[2] - 0.46 > 0.15
                state["lifted"] = state["lifted"] + 1 if lifted else state["lifted"]
                if not state["fired"] and state["lifted"] == 15:
                    m.geom_friction[geoms] = [0.001, 0, 0]
                    state["fired"], state["restore"] = True, 20
                if state["restore"] is not None:
                    state["restore"] -= 1
                    if state["restore"] == 0:
                        m.geom_friction[geoms] = f0
                        state["restore"] = None

            log = run_task(env, plan, retries=retries, on_step=hook)
            m.geom_friction[geoms] = f0
            detected += any(not ok for _, ok in log)
            k += env.env._eval_predicate(["in", "alphabet_soup_1", "basket_1_contain_region"])
        print(f"  重试 {retries} 次：夹爪开度发现失败 {detected}/{n}，汤罐最终在篮子里 {k}/{n}")


def test_determinism(task, init):
    print("\n== D. 可重复性 ==")
    plan = [("alphabet_soup_1", "basket_1")]
    finals = []
    for seed in (0, 0, 123):
        env = make_env(task_bddl(task), render=False)
        env.seed(seed)
        reset_to(env, init[3])
        run_task(env, plan)
        finals.append(env.env.sim.get_state().flatten().copy())
        env.close()
    print(f"  同种子两个实例：最大差异 {np.abs(finals[0] - finals[1]).max():.2e}")
    print(f"  不同种子实例、同一初始状态：最大差异 {np.abs(finals[0] - finals[2]).max():.2e}")


def test_custom_bddl(task, init):
    print("\n== E. 自定义任务（改写 BDDL 目标）==")
    src = Path(task_bddl(task)).read_text()
    goal_old = "(And (In alphabet_soup_1 basket_1_contain_region) (In tomato_sauce_1 basket_1_contain_region))"
    assert goal_old in src, "原 BDDL 目标格式与预期不同"
    custom = src.replace(goal_old, "(And (In cream_cheese_1 basket_1_contain_region))")
    custom = custom.replace("(:language put both the alphabet soup and the tomato sauce in the basket)",
                            "(:language put the cream cheese in the basket)")
    path = OUT / "custom_cream_cheese_in_basket.bddl"
    path.write_text(custom)
    env = make_env(str(path), render=False)
    reset_to(env, init[0])   # 物体集合未变，官方初始状态可以直接复用
    print("  语言:", env.language_instruction, "| 目标:", env.env.parsed_problem["goal_state"])
    print("  执行前 success:", env.check_success())
    log = run_task(env, [("cream_cheese_1", "basket_1")])
    print("  技能日志:", log, "| 把奶油奶酪放进篮子后 success:", env.check_success())
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--video", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    task = benchmark.get_benchmark_dict()["libero_10"]().get_task(0)
    init = load_init_states("libero_10", task)

    env = test_task(task, init, args.episodes, args.video)
    test_set_pose(env, init, rng)
    test_fault(env, init, rng)
    test_determinism(task, init)
    test_custom_bddl(task, init)
    print(f"\n视频在 {OUT}/")


if __name__ == "__main__":
    main()
