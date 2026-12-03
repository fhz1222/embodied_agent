"""Phase 0 · LIBERO 冒烟测试（在 conda 环境 `libero` 中运行）。

加载一个 LIBERO 任务，设置官方固定初始状态，跑随机动作，保存双视角视频，
打印观测键、任务语言、成功判定等信息。

用法：
    conda activate libero
    MUJOCO_GL=egl python phase0/libero_tests/libero_smoke.py --suite libero_10 --task 0
"""

import argparse
import os
import pickle
import zipfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def load_init_states(suite, task):
    """LIBERO 的 .pruned_init 是 torch.save 格式，但内容是 numpy 数组，不装 torch 也能读。"""
    path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        return pickle.loads(z.read(name))


def make_env(task, size=256):
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)


def frame(obs):
    return np.concatenate([obs["agentview_image"][::-1], obs["robot0_eye_in_hand_image"][::-1]], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--out", default="phase0/outputs/libero/smoke.mp4")
    args = parser.parse_args()

    bench = benchmark.get_benchmark_dict()[args.suite]()
    print(f"{args.suite}: {bench.n_tasks} 个任务")
    task = bench.get_task(args.task)
    print("任务语言:", task.language)
    print("BDDL:", task.bddl_file)

    init_states = load_init_states(args.suite, task)
    print("固定初始状态:", np.shape(init_states))

    env = make_env(task)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[0])
    inner = env.env
    print("robosuite 环境类:", type(inner).__name__, "| 控制器:", inner.robots[0].controller.name,
          "| action_dim:", inner.action_dim, "| control_freq:", inner.control_freq)
    print("obs keys:")
    for k, v in obs.items():
        print(f"  {k:40s} {np.shape(v)}")
    print("物体:", list(inner.objects_dict.keys()))
    print("固定装置:", list(inner.fixtures_dict.keys()))
    print("目标谓词:", inner.parsed_problem["goal_state"])

    rng = np.random.default_rng(0)
    frames = [frame(obs)]
    for _ in range(args.steps):
        obs, reward, done, info = env.step(rng.uniform(-1, 1, 7) * 0.5)
        frames.append(frame(obs))
    print("随机动作后 success:", env.check_success() if hasattr(env, "check_success") else inner._check_success())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(out), format="FFMPEG", fps=20, codec="libx264", pixelformat="yuv420p")
    for f in frames:
        w.append_data(f)
    w.close()
    print(f"saved {len(frames)} frames -> {out}")
    env.close()


if __name__ == "__main__":
    main()
