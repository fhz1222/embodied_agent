"""Phase 0 · 6.2 验证项：末端执行器控制。

用默认 OSC_POSE 控制器（delta 输入，基座坐标系），在外面套一个简单的比例闭环，
测后面 Move / Pick / Place 脚本技能会用到的几种能力：

  A. 到达精度：移动到工作空间内随机目标点，姿态保持竖直向下
  B. 姿态控制：原地绕竖直轴旋转（抓取时对齐方块朝向）
  C. 直线下降：竖直下降 15 cm 时的水平偏移（抓取前的接近动作）
  D. 夹爪：空抓闭合 / 张开所需步数和开度

用法：
    MUJOCO_GL=egl python phase0/test_eef_control.py --trials 30
"""

import argparse

import numpy as np
import robosuite as suite
from scipy.spatial.transform import Rotation as R

POS_SCALE = 0.05   # 动作 1.0 对应 5 cm（控制器 output_max）
ROT_SCALE = 0.5    # 动作 1.0 对应 0.5 rad
REACH_TOL = 0.005  # 5 mm
MAX_STEPS = 100


class Arm:
    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        robot = env.robots[0]
        sid = robot.eef_site_id          # robosuite 1.5 是 {"right": id}，1.4（LIBERO）是 int
        self.site = sid["right"] if isinstance(sid, dict) else sid
        base = self.sim.model.body_name2id(robot.robot_model.root_body)
        self.base_R = self.sim.data.body_xmat[base].reshape(3, 3).copy()
        self.gripper = None
        self.gripper_obs = "robot0_gripper_qpos"

    def pos(self):
        return self.sim.data.site_xpos[self.site].copy()

    def rot(self):
        return R.from_matrix(self.sim.data.site_xmat[self.site].reshape(3, 3))

    def action(self, target_pos, target_rot, grip=-1.0, max_step=POS_SCALE):
        """世界坐标系下的目标 -> 基座坐标系下归一化的 delta 动作。

        max_step 限制每步位置增量（米），用来控制接近速度、减小过冲。
        """
        dp = self.base_R.T @ (target_pos - self.pos())
        norm = np.linalg.norm(dp)
        if norm > max_step:
            dp = dp * (max_step / norm)
        dr = self.base_R.T @ (target_rot * self.rot().inv()).as_rotvec()
        a = np.zeros(self.env.action_dim)
        a[:3] = np.clip(dp / POS_SCALE, -1, 1)
        a[3:6] = np.clip(dr / ROT_SCALE, -1, 1)
        a[6] = grip
        return a

    def ori_err_deg(self, target_rot):
        return float(np.degrees((target_rot * self.rot().inv()).magnitude()))

    def go(self, target_pos, target_rot, grip=-1.0, max_steps=MAX_STEPS, tol=REACH_TOL,
           trace=None, max_step=POS_SCALE, settle_steps=3, still=0.0005, on_step=None):
        """闭环移动到目标，返回 (到达步数或 None, 最终位置误差, 最终姿态误差, obs)。

        “到达”= 误差 < tol，且连续 settle_steps 步每步移动 < still（已停稳，不是路过）。
        on_step(obs) 每步调用一次，用于录像等。
        """
        reached, calm, prev = None, 0, self.pos()
        for t in range(max_steps):
            obs, *_ = self.env.step(self.action(target_pos, target_rot, grip, max_step))
            if on_step is not None:
                on_step(obs)
            cur = self.pos()
            if trace is not None:
                trace.append(cur)
            moved = np.linalg.norm(cur - prev)
            prev = cur
            calm = calm + 1 if (np.linalg.norm(target_pos - cur) < tol and moved < still) else 0
            if calm >= settle_steps:
                reached = t + 1
                break
        # 到达后再保持 10 步，看能否稳住
        for _ in range(10):
            obs, *_ = self.env.step(self.action(target_pos, target_rot, grip))
            if on_step is not None:
                on_step(obs)
        return reached, float(np.linalg.norm(target_pos - self.pos())), self.ori_err_deg(target_rot), obs


def summarize(name, values, unit):
    v = np.array(values, dtype=float)
    print(f"  {name}: 平均 {v.mean():.2f}{unit}, 中位 {np.median(v):.2f}{unit}, 最大 {v.max():.2f}{unit}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    env = suite.make(
        "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, control_freq=20, horizon=100000, seed=args.seed,
    )
    env.reset()
    arm = Arm(env)
    table_z = env.table_offset[2]
    down = arm.rot()  # 初始姿态：夹爪竖直向下
    print(f"初始末端位置 {np.round(arm.pos(), 3)}，桌面高度 {table_z}")

    # ---------- A. 到达精度 ----------
    print("\n== A. 到达随机目标点（保持竖直向下）==")
    steps, pos_err, ori_err, fails = [], [], [], 0
    for _ in range(args.trials):
        target = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2),
                           table_z + rng.uniform(0.03, 0.30)])
        reached, pe, oe, _ = arm.go(target, down)
        if reached is None:
            fails += 1
        else:
            steps.append(reached)
        pos_err.append(pe * 1000)
        ori_err.append(oe)
    print(f"  {MAX_STEPS} 步内到达 5mm 以内：{args.trials - fails}/{args.trials}")
    if steps:
        summarize("到达步数", steps, " 步")
    summarize("保持 10 步后位置误差", pos_err, " mm")
    summarize("姿态误差", ori_err, "°")

    # ---------- B. 姿态控制 ----------
    print("\n== B. 原地绕竖直轴旋转 ==")
    center = np.array([0.0, 0.0, table_z + 0.15])
    arm.go(center, down)
    yaw_err, yaw_pos_err = [], []
    for yaw in [-90, -45, 45, 90, 0]:
        target_rot = R.from_euler("z", yaw, degrees=True) * down
        reached, pe, oe, _ = arm.go(center, target_rot, tol=0.0, max_steps=60)
        yaw_err.append(oe)
        yaw_pos_err.append(pe * 1000)
        print(f"  yaw {yaw:+4d}°：姿态误差 {oe:.2f}°，位置漂移 {pe * 1000:.2f} mm")

    # ---------- C. 直线下降 ----------
    print("\n== C. 竖直下降 15 cm（限速每步 1 cm）==")
    devs = []
    for _ in range(10):
        xy = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.2, 0.2)])
        start = np.array([*xy, table_z + 0.20])
        arm.go(start, down)
        trace = []
        arm.go(start - np.array([0, 0, 0.15]), down, trace=trace, max_step=0.01)
        trace = np.array(trace)
        devs.append(np.max(np.linalg.norm(trace[:, :2] - xy, axis=1)) * 1000)
    summarize("下降过程中最大水平偏移", devs, " mm")
    final_z = arm.pos()[2] - table_z
    print(f"  最后一次下降结束时离桌面 {final_z * 1000:.1f} mm（目标 50 mm）")

    # ---------- D. 夹爪 ----------
    print("\n== D. 夹爪空抓 ==")
    arm.go(center, down)
    hold = arm.pos()
    for label, g in [("闭合", 1.0), ("张开", -1.0)]:
        prev, settled_at = None, None
        for t in range(40):
            obs, *_ = env.step(arm.action(hold, down, grip=g))
            q = obs["robot0_gripper_qpos"].copy()
            if prev is not None and np.abs(q - prev).max() < 1e-4 and settled_at is None:
                settled_at = t + 1
            prev = q
        width = (q[0] - q[1]) * 1000
        print(f"  {label}：{settled_at} 步稳定，手指开度 {width:.1f} mm，qpos {np.round(q, 4)}")

    env.close()


if __name__ == "__main__":
    main()
