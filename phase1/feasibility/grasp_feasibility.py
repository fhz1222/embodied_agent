"""Phase 1 · 开发任务集可行性测试：候选场景里每种物体能否被脚本稳定抓放。

候选场景（都复用 libero_10 任务的场景与官方 50 个初始状态，只改评测目标）：
  S2  LIVING_ROOM_SCENE2：7 种罐 / 盒 / 瓶 → 篮子
  S6  LIVING_ROOM_SCENE6：两只杯子 + 布丁 → 盘子 / 盘子右侧区域
  S5  LIVING_ROOM_SCENE5：三只杯子 → 左盘 / 右盘

每个回合只做一次 pick → place（不重试），用 LIBERO 自带谓词判定，另记失败阶段和对其他物体的碰撞。

抓取规划（Oracle：读物体网格顶点的真实位置）：
  - 普通物体：水平面上做 PCA，手指沿短轴闭合；短轴也超过夹爪开度则判为不可抓。
  - 杯子（名字含 mug）：夹把手对侧的杯沿，一指在杯内、一指在杯外。
放置：抓取时记下“夹爪相对物体底部中心”的偏移，把物体底部送到目标上方再松开。

用法（conda 环境 libero）：
    MUJOCO_GL=egl python phase1/feasibility/grasp_feasibility.py --episodes 50 --workers 16
    NO_COLLISION_CHECK=1 MUJOCO_GL=egl python ...          # 对照：关闭抓取前的碰撞检查
    MUJOCO_GL=egl python ... --only cream_cheese --episodes 3 --video   # 录像排查
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase0"))
sys.path.insert(0, str(ROOT / "phase0" / "libero_tests"))

OUT = ROOT / "phase1" / "feasibility" / "outputs"
MAX_OPEN = 0.075        # 夹爪最大开度 79 mm，留 4 mm 余量
FINGER_DEPTH = 0.03     # 指尖插到物体顶面以下的深度
MUG_DEPTH = 0.03        # 杯沿抓取深度（0.02 时白瓷杯会在夹爪里绕夹点转动）
HOVER, LIFT, DESCEND = 0.10, 0.20, 0.01
MOVED = 0.02            # 其他物体位移超过 2 cm 记为碰撞

# (场景, libero_10 任务号, 物体, 目标, 谓词)；目标是物体名或桌面区域 site 名
COMBOS = []
for o in ["alphabet_soup_1", "tomato_sauce_1", "cream_cheese_1", "butter_1", "ketchup_1", "milk_1", "orange_juice_1"]:
    COMBOS.append(("S2", 0, o, "basket_1", ("in", o, "basket_1_contain_region")))
for o in ["porcelain_mug_1", "red_coffee_mug_1", "chocolate_pudding_1"]:
    COMBOS.append(("S6", 6, o, "plate_1", ("on", o, "plate_1")))
    COMBOS.append(("S6", 6, o, "living_room_table_plate_right_region",
                   ("on", o, "living_room_table_plate_right_region")))
for o in ["porcelain_mug_1", "red_coffee_mug_1", "white_yellow_mug_1"]:
    COMBOS.append(("S5", 4, o, "plate_1", ("on", o, "plate_1")))
    COMBOS.append(("S5", 4, o, "plate_2", ("on", o, "plate_2")))


# ---------------------------------------------------------------- 几何（特权信息）
def body_tree(model, root):
    ids = {root}
    for b in range(model.nbody):
        p = b
        while p not in ids and p != 0:
            p = model.body_parentid[p]
        if p in ids:
            ids.add(b)
    return ids


def object_points(sim, name, env):
    """物体所有 geom 的世界坐标点云（网格取顶点，基本形状取包围盒角点）。"""
    m, d = sim.model, sim.data
    bodies = body_tree(m, env.obj_body_id[name])
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in bodies or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue                     # 只取参与碰撞的几何体（视觉网格通常更大）
        xpos, xmat = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == 7:          # mesh
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            local = m.mesh_vert[a:a + n]
        else:
            s, t = m.geom_size[g], m.geom_type[g]
            if t == 6:                       # box：三个半边长
                s = s[:3]
            elif t == 2:                     # sphere：半径
                s = np.array([s[0]] * 3)
            elif t == 3:                     # capsule：半径 + 半高
                s = np.array([s[0], s[0], s[1] + s[0]])
            else:                            # cylinder 等：半径 + 半高
                s = np.array([s[0], s[0], s[1]])
            local = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
        pts.append(local @ xmat.T + xpos)
    return np.concatenate(pts)


def finger_axis(sim):
    """当前两指连线方向（世界坐标，水平分量单位化）。"""
    m, d = sim.model, sim.data
    left = d.body_xpos[m.body_name2id("gripper0_leftfinger")]
    right = d.body_xpos[m.body_name2id("gripper0_rightfinger")]
    v = (left - right)[:2]
    return v / np.linalg.norm(v)


def grasp_candidates(pts, is_mug):
    """按优先级返回候选 [(抓取点, 手指闭合方向)]，以及几何说明。"""
    zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
    if is_mug:
        rim = pts[pts[:, 2] > zmax - 0.008][:, :2]
        c = (rim.min(0) + rim.max(0)) / 2               # 杯口中心（杯沿高于把手）
        r = np.linalg.norm(rim - c, axis=1).max()        # 杯口外半径
        dist = np.linalg.norm(pts[:, :2] - c, axis=1)
        h = pts[dist.argmax(), :2] - c                    # 离杯口中心最远的点 = 把手方向
        h /= np.linalg.norm(h)
        cands = []
        for a in (0, 40, -40, 80, -80):                   # 把手对侧优先，再沿杯沿两侧转开
            rot = R.from_rotvec([0, 0, np.radians(a)]).as_matrix()[:2, :2]
            radial = rot @ (-h)
            g = c + radial * (r - 0.006)                  # 杯壁中线附近，一指在内一指在外
            cands.append((np.array([*g, zmax - MUG_DEPTH]), radial))
        return cands, f"mug r={r * 1000:.0f}mm"
    xy = pts[:, :2]
    c0 = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c0, full_matrices=False)
    u, v = vt[0], vt[1]
    pu, pv = (xy - c0) @ u, (xy - c0) @ v
    lu, lv = np.ptp(pu), np.ptp(pv)
    center = c0 + u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
    z = max(zmin + 0.015, zmax - FINGER_DEPTH)
    cands = []
    for close, along, length in ((v, u, lu), (u, v, lv)):  # 先试沿短轴闭合
        if np.ptp((xy - c0) @ close) >= MAX_OPEN:
            continue
        for off in (0.0, 0.015, -0.015, 0.025, -0.025):   # 沿另一轴偏移抓取点，避开邻居
            if abs(off) <= max(0.0, length / 2 - 0.02):
                cands.append((np.array([*(center + along * off), z]), close))
    return cands, f"{lu * 1000:.0f}x{lv * 1000:.0f}x{(zmax - zmin) * 1000:.0f}mm"


def gripper_cloud(sim, site):
    """张开状态下夹爪 + 手掌的点云，表示在夹爪 site 坐标系里（每回合开始时取一次）。"""
    m, d = sim.model, sim.data
    names = ("robot0_right_hand", "gripper0_")
    bodies = {b for b in range(m.nbody) if (m.body_id2name(b) or "").startswith(names)}
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in bodies and m.geom_type[g] == 7 and (m.geom_contype[g] or m.geom_conaffinity[g]):
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            pts.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    pts = np.concatenate(pts)
    Rs, ps = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
    return (pts - ps) @ Rs                                  # 世界 → site 坐标系


def collides(grip_local, rot, gpos, others, margin=0.008):
    """夹爪竖直下降到 gpos 的过程中会不会碰到其他物体。

    夹爪点云放到抓取位姿后，若某个其他物体的点在水平面上离某个夹爪点 < margin，
    且高度高于该夹爪点（下降时会被扫到），判为碰撞。
    """
    g = grip_local @ rot.as_matrix().T + gpos
    g = g[g[:, 2] < gpos[2] + 0.15]                         # 只看手掌及以下
    lo, hi = g[:, :2].min(0) - margin, g[:, :2].max(0) + margin
    o = others[np.all((others[:, :2] > lo) & (others[:, :2] < hi), axis=1)]
    if len(o) == 0:
        return False
    gs = g[::max(1, len(g) // 800)]
    for chunk in np.array_split(o, max(1, len(o) // 500)):
        dxy = np.linalg.norm(chunk[:, None, :2] - gs[None, :, :2], axis=2)
        if np.any((dxy < margin) & (chunk[:, None, 2] > gs[None, :, 2] - 0.005)):
            return True
    return False


def yaw_rot(down, sim, close_dir):
    """绕世界 z 轴转 yaw，使手指连线对准 close_dir（取 ±90° 以内的解）。"""
    f = finger_axis(sim)
    ang = np.arctan2(close_dir[1], close_dir[0]) - np.arctan2(f[1], f[0])
    ang = (ang + np.pi / 2) % np.pi - np.pi / 2
    return R.from_rotvec([0, 0, ang]) * down


# ---------------------------------------------------------------- 一个回合
def run_episode(env, arm, combo):
    from test_libero import gripper_width
    _, _, obj, target, pred = combo
    e, sim = env.env, env.env.sim
    names = list(e.objects_dict)
    start = {n: sim.data.body_xpos[e.obj_body_id[n]].copy() for n in names}
    rec = {"stage": "ok"}

    pts = object_points(sim, obj, e)
    zmin0 = pts[:, 2].min()
    up0 = sim.data.body_xmat[e.obj_body_id[obj]].reshape(3, 3).T @ np.array([0, 0, 1.0])
    cands, rec["geom"] = grasp_candidates(pts, "mug" in obj)
    if not cands:
        rec["stage"] = "too_wide"
        return rec
    down = arm.rot()
    grip_local = gripper_cloud(sim, arm.site)
    others = np.concatenate([object_points(sim, n, e) for n in names if n != obj])
    plan = None
    for i, (gp, close) in enumerate(cands):
        rot = yaw_rot(down, sim, close)
        if os.environ.get("NO_COLLISION_CHECK") or not collides(grip_local, rot, gp, others):
            plan = (gp, rot)
            rec["cand"] = i
            break
    if plan is None:
        rec["stage"] = "blocked"          # 技能拒绝执行：所有候选抓取都会碰到邻近物体
        return rec
    gp, rot = plan

    def go(p, grip, **kw):
        _, err, _, obs = arm.go(p, rot, grip=grip, max_steps=250, **kw)
        return err, obs

    def hold(p, grip, n):
        for _ in range(n):
            obs, *_ = env.step(arm.action(p, rot, grip))
        return obs

    # pick：悬停高度要让指尖高过附近所有物体，再竖直下降（下降段由 collides 检查）
    near = others[np.linalg.norm(others[:, :2] - gp[:2], axis=1) < 0.25]
    hover_z = max(gp[2] + HOVER, (near[:, 2].max() if len(near) else 0) + 0.03)
    go(np.array([*arm.pos()[:2], max(arm.pos()[2], hover_z)]), -1.0)
    go(np.array([*gp[:2], hover_z]), -1.0)
    go(gp, -1.0, max_step=DESCEND)
    obs = hold(gp, 1.0, 20)
    rec["width_mm"] = round(gripper_width(obs) * 1000, 1)
    ref = object_points(sim, obj, e)
    bottom = np.array([*((ref[:, :2].min(0) + ref[:, :2].max(0)) / 2), ref[:, 2].min()])
    d = arm.pos() - bottom                              # 夹爪相对物体底部中心的偏移
    go(gp + [0, 0, LIFT], 1.0)
    if sim.data.body_xpos[e.obj_body_id[obj]][2] - start[obj][2] < 0.05:
        rec["stage"] = "grasp"

    # place：目标表面
    if target in e.objects_dict:
        tp = object_points(sim, target, e)
        txy = (tp[:, :2].min(0) + tp[:, :2].max(0)) / 2
        surface = tp[:, 2].max() + (0.02 if "basket" in target else 0.005)
    else:
        txy = sim.data.site_xpos[sim.model.site_name2id(target)][:2].copy()
        surface = zmin0 + 0.005
    goal = np.array([*txy, surface]) + d
    travel_z = max(arm.pos()[2], goal[2] + 0.08)
    go(np.array([*arm.pos()[:2], travel_z]), 1.0)
    go(np.array([*goal[:2], travel_z]), 1.0)
    if rec["stage"] == "ok" and sim.data.body_xpos[e.obj_body_id[obj]][2] - start[obj][2] < 0.05:
        rec["stage"] = "drop"
    go(goal, 1.0, max_step=DESCEND)
    hold(goal, -1.0, 15)
    go(goal + [0, 0, HOVER], -1.0)
    hold(arm.pos(), -1.0, 20)

    rec["success"] = bool(e._eval_predicate(list(pred)))
    up = sim.data.body_xmat[e.obj_body_id[obj]].reshape(3, 3) @ up0
    rec["tilt"] = round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 1)
    if not rec["success"] and rec["stage"] == "ok":
        rec["stage"] = "place"
    others = [n for n in names if n not in (obj, target)]
    rec["moved"] = [n for n in others if np.linalg.norm(sim.data.body_xpos[e.obj_body_id[n]] - start[n]) > MOVED]
    return rec


def worker(args):
    ci, episodes, video = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from libero_smoke import load_init_states
    from test_libero import make_env, task_bddl, reset_to, settle, recorder, save_video
    from test_eef_control import Arm
    combo = COMBOS[ci]
    task = benchmark.get_benchmark_dict()["libero_10"]().get_task(combo[1])
    init = load_init_states("libero_10", task)
    env = make_env(task_bddl(task), render=bool(video), size=256)
    out = []
    for ep in range(episodes):
        reset_to(env, init[ep % len(init)])
        settle(env)
        frames = []
        if video:                       # Arm 直接调用内层 robosuite 环境的 step，钩子挂在内层
            inner = env.env
            orig = inner.step

            def step(a, _orig=orig):
                r = _orig(a)
                recorder(frames)(r[0])
                return r
            inner.step = step
        rec = run_episode(env, Arm(env.env), combo)
        if video:
            inner.step = orig
            tag = "ok" if rec.get("success") else "fail_" + rec["stage"]
            save_video(frames, OUT / "videos" / f"{combo[0]}_{combo[2]}_to_{combo[3]}_init{ep:02d}_{tag}.mp4")
        rec["init"] = ep
        out.append(rec)
    env.close()
    return ci, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", type=str, default="", help="只跑物体名包含该字符串的组合")
    ap.add_argument("--video", action="store_true", help="录像（建议配合 --only 和小 --episodes）")
    args = ap.parse_args()
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    idx = [i for i, c in enumerate(COMBOS) if args.only in c[2] or args.only in c[3]]
    t0 = time.time()
    with Pool(min(args.workers, len(idx))) as pool:
        results = dict(pool.map(worker, [(i, args.episodes, args.video) for i in idx]))
    rows = []
    for i in idx:
        sc, _, obj, target, _ = COMBOS[i]
        recs = results[i]
        k = sum(r.get("success", False) for r in recs)
        stages = {}
        for r in recs:
            if not r.get("success"):
                stages[r["stage"]] = stages.get(r["stage"], 0) + 1
        moved = sum(bool(r.get("moved")) for r in recs)
        toppled = sum(r.get("success", False) and r.get("tilt", 0) > 30 for r in recs)
        alt = sum(r.get("cand", 0) > 0 for r in recs)
        rows.append(dict(scene=sc, obj=obj, target=target, k=k, n=len(recs), fails=stages, moved=moved,
                         toppled_success=toppled, alt_grasp=alt, geom=recs[0].get("geom"),
                         width_mm=float(np.median([r.get("width_mm", 0) for r in recs if "width_mm" in r] or [0])),
                         failed_inits=[r["init"] for r in recs if not r.get("success")],
                         episodes=recs))
        print(f"{sc} {obj:22} -> {target:38} {k:3}/{len(recs)}  fails {stages}  collateral {moved}"
              f"  toppled-but-success {toppled}  alt-grasp {alt}"
              f"  [{rows[-1]['geom']}, closed {rows[-1]['width_mm']}mm]", flush=True)
    tag = f"_{args.only}" if args.only else ""
    (OUT / f"results{tag}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"耗时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
