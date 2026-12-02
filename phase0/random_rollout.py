"""Phase 0 · 第 2 步：用随机动作跑通一个 robosuite 场景，并保存双视角视频。

顺带打印 6.2 中几个验证项相关的信息：观测键、相机图像、物体真实位姿。

用法：
    MUJOCO_GL=egl python phase0/random_rollout.py --steps 200
"""

import argparse
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import robosuite as suite

CAMERAS = ["agentview", "robot0_eye_in_hand"]


def frame_from_obs(obs: dict) -> np.ndarray:
    # robosuite 默认 OpenGL 图像坐标，上下颠倒，需翻转
    views = [obs[f"{cam}_image"][::-1] for cam in CAMERAS]
    return np.concatenate(views, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Lift")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--out", default="phase0/outputs/random_rollout.mp4")
    args = parser.parse_args()

    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}  robosuite {suite.__version__}")

    env = suite.make(
        env_name=args.env,
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=CAMERAS,
        camera_heights=args.size,
        camera_widths=args.size,
        control_freq=20,
        horizon=args.steps,
        seed=args.seed,
    )
    obs = env.reset()

    print("action_dim:", env.action_dim)
    print("obs keys:")
    for k, v in obs.items():
        print(f"  {k:32s} {np.shape(v)}")

    # 物体真实位姿（仅 Evaluator / Oracle 技能可用，这里只是验证能读到）
    cube_body = env.sim.model.body_name2id(env.cube.root_body)
    print("cube true pos :", env.sim.data.body_xpos[cube_body])
    print("cube true quat:", env.sim.data.body_xquat[cube_body])

    rng = np.random.default_rng(args.seed)
    low, high = env.action_spec
    frames = [frame_from_obs(obs)]
    for _ in range(args.steps):
        action = rng.uniform(low, high)
        obs, reward, done, info = env.step(action)
        frames.append(frame_from_obs(obs))
        if done:
            break

    print("eef pos at end :", obs["robot0_eef_pos"])
    print("cube pos at end:", env.sim.data.body_xpos[cube_body])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 显式指定 FFMPEG：robosuite 会导入 cv2，imageio 自动选插件时写出的 mp4 是乱码
    writer = imageio.get_writer(
        str(out), format="FFMPEG", fps=20, codec="libx264", pixelformat="yuv420p"
    )
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"saved {len(frames)} frames -> {out}")
    env.close()


if __name__ == "__main__":
    main()
