"""抓取与放置的几何规划（纯 numpy，输入是特权点云）。

来源：phase1/feasibility/grasp_feasibility.py，结论见 phase1/feasibility/REPORT.md。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

MAX_OPEN = 0.075        # 夹爪最大开度 79 mm，留 4 mm 余量
FINGER_DEPTH = 0.03     # 指尖插到物体顶面以下的深度
MUG_DEPTH = 0.03        # 杯沿抓取深度
COLLISION_MARGIN = 0.008


def grasp_candidates(pts: np.ndarray, is_mug: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """按优先级返回候选 [(抓取点, 手指闭合方向 xy)]。

    普通物体：水平面 PCA，先试沿短轴闭合，再沿另一轴偏移抓取点（避开邻居）。
    杯子：夹把手对侧的杯沿（一指在杯内、一指在杯外），再沿杯沿两侧转开。
    """
    zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
    if is_mug:
        rim = pts[pts[:, 2] > zmax - 0.008][:, :2]
        c = (rim.min(0) + rim.max(0)) / 2
        r = np.linalg.norm(rim - c, axis=1).max()
        far = pts[np.linalg.norm(pts[:, :2] - c, axis=1).argmax(), :2] - c     # 把手方向
        h = far / np.linalg.norm(far)
        out = []
        for a in (0, 40, -40, 80, -80):
            radial = R.from_rotvec([0, 0, np.radians(a)]).as_matrix()[:2, :2] @ (-h)
            out.append((np.array([*(c + radial * (r - 0.006)), zmax - MUG_DEPTH]), radial))
        return out
    xy = pts[:, :2]
    c0 = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c0, full_matrices=False)
    u, v = vt[0], vt[1]
    pu, pv = (xy - c0) @ u, (xy - c0) @ v
    lu, lv = np.ptp(pu), np.ptp(pv)
    center = c0 + u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
    z = max(zmin + 0.015, zmax - FINGER_DEPTH)
    out = []
    for close, along, length in ((v, u, lu), (u, v, lv)):
        if np.ptp((xy - c0) @ close) >= MAX_OPEN:
            continue
        for off in (0.0, 0.015, -0.015, 0.025, -0.025):
            if abs(off) <= max(0.0, length / 2 - 0.02):
                out.append((np.array([*(center + along * off), z]), close))
    return out


def yaw_rot(down: R, finger_xy: np.ndarray, close_dir: np.ndarray) -> R:
    """绕世界 z 轴转 yaw，使手指连线对准 close_dir（取 ±90° 以内的解）。"""
    ang = np.arctan2(close_dir[1], close_dir[0]) - np.arctan2(finger_xy[1], finger_xy[0])
    ang = (ang + np.pi / 2) % np.pi - np.pi / 2
    return R.from_rotvec([0, 0, ang]) * down


def collides(grip_local: np.ndarray, rot: R, gpos: np.ndarray, others: np.ndarray,
             margin: float = COLLISION_MARGIN) -> bool:
    """夹爪竖直下降到 gpos 的过程中会不会扫到其他物体。

    夹爪点云放到抓取位姿；某个其他物体的点在水平面上离某个夹爪点 < margin，
    且高于该夹爪点（下降时会被扫到），判为碰撞。阈值待用实际碰撞结果校准（Phase 1 待办）。
    """
    g = grip_local @ rot.as_matrix().T + gpos
    g = g[g[:, 2] < gpos[2] + 0.15]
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


CLEAR_ENOUGH = 0.01     # 余量超过 1 cm 视为同样安全，再按偏好挑点


def free_spot(center: np.ndarray, half: np.ndarray, others: np.ndarray, radius: float,
              table_z: float, grid: float = 0.005, prefer: str = "center") -> tuple[np.ndarray, float]:
    """在矩形范围内（物体中心的可选范围）找落点。

    排序：先看余量（到最近障碍的水平距离 − 物体半径，封顶 CLEAR_ENOUGH），再按偏好：
    - "center"：离范围中心最近（桌面区域）；
    - "edge"：离中心最远，即靠角落（容器：给后面放入的物品留空间）。
    返回 (落点 xy, 余量)；余量为负表示放不下。

    来源：LIBERO 的“盘子左/右侧区域”靠盘子一侧常被盘沿占住；篮子正中放了第一件，第二件就会压在上面。
    """
    xs = np.arange(-half[0], half[0] + 1e-9, grid)
    ys = np.arange(-half[1], half[1] + 1e-9, grid)
    cand = np.array([[center[0] + x, center[1] + y] for x in xs for y in ys])
    obs = others[others[:, 2] > table_z + 0.005][:, :2]
    near = obs[np.all(np.abs(obs - center[:2]) < half + radius + 0.05, axis=1)] if len(obs) else obs
    if len(near):
        clear = np.array([np.linalg.norm(near - c, axis=1).min() for c in cand]) - radius
    else:
        clear = np.full(len(cand), np.inf)
    dist = np.linalg.norm(cand - center[:2], axis=1)
    tie = dist if prefer == "center" else -dist
    k = np.lexsort((tie, -np.minimum(clear, CLEAR_ENOUGH)))[0]
    return cand[k], float(clear[k])
