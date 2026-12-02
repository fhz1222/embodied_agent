"""Phase 0 · 6.2 验证项：运行时能否直接设置物体位姿。

这是瞬移技能和部分故障注入（如“执行中目标物体被挪动”）的前提。

测试内容：
  A. 合法位姿：回合进行中（机械臂已随机运动过）把方块瞬移到桌面随机位置，
     空跑等待物理稳定，检查位置、姿态、速度、观测和画面是否都跟着变。
  B. 不合理位姿：嵌入桌面、悬空、与机械臂重叠，检查合理性校验能否识别。

用法：
    MUJOCO_GL=egl python phase0/test_set_pose.py --trials 20
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import robosuite as suite

SETTLE_STEPS = 20          # 20Hz 下 1 秒
TOL_XY = 0.005             # 5 mm
TOL_Z = 0.003              # 3 mm
TOL_TILT_DEG = 5.0
TOL_SPEED = 0.01           # 1 cm/s
PENETRATION = -0.001       # 接触距离小于 -1 mm 视为穿插


class CubeProbe:
    """封装对 Lift 环境中方块的特权读写（只给瞬移技能 / Evaluator 用）。"""

    def __init__(self, env):
        self.env = env
        self.sim = env.sim
        self.joint = env.cube.joints[0]
        self.body = self.sim.model.body_name2id(env.cube.root_body)
        self.geoms = {self.sim.model.geom_name2id(g) for g in env.cube.contact_geoms}
        self.half = np.array(env.cube.size)
        self.table_z = env.table_offset[2]
        self.rest_z = self.table_z + self.half[2]
        robot_geoms = set()
        for r in env.robots:
            names = r.robot_model.contact_geoms + r.gripper["right"].contact_geoms
            robot_geoms |= {self.sim.model.geom_name2id(n) for n in names}
        self.robot_geoms = robot_geoms

    def set_pose(self, pos, yaw):
        quat_wxyz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        self.sim.data.set_joint_qpos(self.joint, np.concatenate([pos, quat_wxyz]))
        self.sim.data.set_joint_qvel(self.joint, np.zeros(6))
        self.sim.forward()

    def pos(self):
        return self.sim.data.body_xpos[self.body].copy()

    def tilt_deg(self):
        z_axis = self.sim.data.body_xmat[self.body].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(z_axis[2], -1, 1))))

    def speed(self):
        return float(np.linalg.norm(self.sim.data.get_joint_qvel(self.joint)[:3]))

    def contacts(self):
        """返回 (最深穿插距离, 是否碰到机器人)。"""
        deepest, touches_robot = 0.0, False
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.geoms:
                deepest = min(deepest, c.dist)
                if pair & self.robot_geoms:
                    touches_robot = True
        return deepest, touches_robot


def hold_action(env):
    a = np.zeros(env.action_dim)
    a[-1] = -1.0  # 夹爪张开
    return a


def settle(env, n=SETTLE_STEPS):
    obs = None
    for _ in range(n):
        obs, *_ = env.step(hold_action(env))
    return obs


def check_placement(probe, target, settle_fn):
    """瞬移后的合理性校验：设置后立即查穿插 / 碰撞，稳定后查位姿偏差。"""
    deepest, touches_robot = probe.contacts()
    obs = settle_fn()
    p = probe.pos()
    r = {
        "penetration_mm": round(-deepest * 1000, 2),
        "touches_robot": touches_robot,
        "xy_err_mm": round(float(np.linalg.norm(p[:2] - target[:2])) * 1000, 2),
        "z_err_mm": round(float(p[2] - target[2]) * 1000, 2),
        "tilt_deg": round(probe.tilt_deg(), 2),
        "speed": round(probe.speed(), 4),
        "obs_matches": bool(np.allclose(obs["cube_pos"], p, atol=1e-6)),
    }
    r["valid"] = (
        deepest > PENETRATION
        and not touches_robot
        and r["xy_err_mm"] < TOL_XY * 1000
        and abs(r["z_err_mm"]) < TOL_Z * 1000
        and r["tilt_deg"] < TOL_TILT_DEG
        and r["speed"] < TOL_SPEED
    )
    return r, obs


def cube_pixel_shift(img_a, img_b):
    """红色像素质心的位移（像素），用来确认画面确实变了。"""
    def centroid(img):
        img = img.astype(int)
        mask = (img[..., 0] > 120) & (img[..., 1] < 60) & (img[..., 2] < 60)
        ys, xs = np.nonzero(mask)
        return np.array([xs.mean(), ys.mean()]) if len(xs) else None
    a, b = centroid(img_a), centroid(img_b)
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="phase0/outputs/set_pose")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    env = suite.make(
        "Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=True,
        use_camera_obs=True, camera_names=["agentview"], camera_heights=256,
        camera_widths=256, control_freq=20, horizon=100000, seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    env.reset()
    probe = CubeProbe(env)
    print(f"cube half size {probe.half}, table z {probe.table_z}, rest z {probe.rest_z:.4f}")

    # ---------- A. 合法位姿 ----------
    print("\n== A. 回合进行中瞬移到合法位姿 ==")
    low, high = env.action_spec
    results = []
    for t in range(args.trials):
        for _ in range(10):  # 先让机械臂随机动一下，模拟“回合进行中”
            obs, *_ = env.step(rng.uniform(low, high) * 0.5)
        img_before = obs["agentview_image"][::-1]
        target = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), probe.rest_z])
        probe.set_pose(target, yaw=rng.uniform(-np.pi, np.pi))
        r, obs = check_placement(probe, target, lambda: settle(env))
        img_after = obs["agentview_image"][::-1]
        r["pixel_shift"] = cube_pixel_shift(img_before, img_after)
        results.append(r)
        print(f"  #{t:02d} target {np.round(target[:2], 3)} -> {r}")
        if t == 0:
            imageio.imwrite(outdir / "A_before_after.png", np.concatenate([img_before, img_after], 1))

    ok = sum(r["valid"] for r in results)
    print(f"  合法位姿通过 {ok}/{len(results)}")
    print(f"  最大 xy 误差 {max(r['xy_err_mm'] for r in results)} mm, "
          f"最大 |z| 误差 {max(abs(r['z_err_mm']) for r in results)} mm, "
          f"观测同步 {all(r['obs_matches'] for r in results)}")

    # ---------- B. 不合理位姿 ----------
    print("\n== B. 不合理位姿能否被校验识别 ==")
    env.reset()
    probe = CubeProbe(env)
    settle(env)
    cases = {
        "嵌入桌面 15mm": np.array([0.05, 0.05, probe.rest_z - 0.015]),
        "悬空 10cm": np.array([0.05, -0.05, probe.rest_z + 0.10]),
    }
    for name, target in cases.items():
        probe.set_pose(target, yaw=0.0)
        r, _ = check_placement(probe, target, lambda: settle(env))
        print(f"  {name:12s} -> valid={r['valid']}  {r}")

    # 放到手指上（夹爪张开时末端中心点在两指之间的空隙里，放那里不会重叠）
    finger = env.sim.model.geom_name2id("gripper0_right_finger1_collision")
    target = env.sim.data.geom_xpos[finger].copy()
    probe.set_pose(target, yaw=0.0)
    r, obs = check_placement(probe, target, lambda: settle(env))
    print(f"  {'与手指重叠':12s} -> valid={r['valid']}  {r}")
    imageio.imwrite(outdir / "B_overlap_finger.png", obs["agentview_image"][::-1])

    env.close()
    print(f"\n图像已保存到 {outdir}/")


if __name__ == "__main__":
    main()
