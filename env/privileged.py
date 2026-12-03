"""仿真真实状态的读写（特权信息）。

只允许 Oracle 脚本技能、瞬移技能和 Evaluator（含故障注入）使用；Agent 代码不得导入本模块
（tests/test_isolation.py 检查）。

所有方法每次都从 LiberoSim 取最新的 sim / model：LIBERO 每次 reset 都会重建模型。
"""

from __future__ import annotations

import numpy as np

MESH = 7


def _box_size(t: int, s: np.ndarray) -> np.ndarray:
    if t == 6:                       # box：三个半边长
        return s[:3]
    if t == 2:                       # sphere
        return np.array([s[0]] * 3)
    if t == 3:                       # capsule：半径 + 半高
        return np.array([s[0], s[0], s[1] + s[0]])
    return np.array([s[0], s[0], s[1]])   # cylinder 等


class SimAccess:
    def __init__(self, libero_sim):
        self._ls = libero_sim
        self._up_ref: dict[str, np.ndarray] = {}

    @property
    def env(self):
        return self._ls.env

    @property
    def sim(self):
        return self._ls.sim

    # -- 物体 -------------------------------------------------------------------
    def object_names(self) -> list[str]:
        return list(self.env.objects_dict)

    def body_id(self, name: str) -> int:
        return self.env.obj_body_id[name]

    def pos(self, name: str) -> np.ndarray:
        return self.sim.data.body_xpos[self.body_id(name)].copy()

    def xmat(self, name: str) -> np.ndarray:
        return self.sim.data.body_xmat[self.body_id(name)].reshape(3, 3).copy()

    def _bodies(self, root: int) -> set[int]:
        m = self.sim.model
        ids = {root}
        for b in range(m.nbody):
            p = b
            while p not in ids and p != 0:
                p = m.body_parentid[p]
            if p in ids:
                ids.add(b)
        return ids

    def geoms(self, name: str, collision_only: bool = True) -> list[int]:
        m = self.sim.model
        bodies = self._bodies(self.body_id(name))
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies
                and (not collision_only or m.geom_contype[g] or m.geom_conaffinity[g])]

    def points(self, name: str) -> np.ndarray:
        """物体碰撞几何体的世界坐标点云（网格取顶点，基本形状取包围盒角点）。"""
        return self._geom_points(self.geoms(name))

    def _geom_points(self, geoms: list[int]) -> np.ndarray:
        m, d = self.sim.model, self.sim.data
        pts = []
        for g in geoms:
            xpos, xmat = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                local = m.mesh_vert[a:a + n]
            else:
                s = _box_size(m.geom_type[g], m.geom_size[g])
                local = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
            pts.append(local @ xmat.T + xpos)
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    def remember_up(self) -> None:
        """记下每个物体当前朝上的局部轴（回合开始、物理稳定后调用）。LIBERO 物体的局部 z 不一定朝上。"""
        self._up_ref = {n: self.xmat(n).T @ np.array([0, 0, 1.0]) for n in self.object_names()}

    def tilt_deg(self, name: str) -> float:
        up = self.xmat(name) @ self._up_ref[name]
        return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))

    def joint(self, name: str) -> str:
        return self.env.objects_dict[name].joints[-1]

    def qpos(self, name: str) -> np.ndarray:
        return self.sim.data.get_joint_qpos(self.joint(name)).copy()

    def set_pose(self, name: str, pos, quat_wxyz) -> None:
        self.sim.data.set_joint_qpos(self.joint(name), np.concatenate([pos, quat_wxyz]))
        self.sim.data.set_joint_qvel(self.joint(name), np.zeros(6))
        self.sim.forward()

    def penetration(self, name: str) -> float:
        """与其他物体的最深穿插距离（负数表示穿插）。"""
        gs = set(self.geoms(name, collision_only=False))
        deepest = 0.0
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            if (c.geom1 in gs) != (c.geom2 in gs):
                deepest = min(deepest, c.dist)
        return deepest

    def touching_gripper(self, name: str) -> bool:
        gs = set(self.geoms(name, collision_only=False))
        gg = set(self.gripper_geoms())
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            if (c.geom1 in gs and c.geom2 in gg) or (c.geom2 in gs and c.geom1 in gg):
                return True
        return False

    # -- 区域与谓词 -------------------------------------------------------------
    def site_pos(self, name: str) -> np.ndarray:
        return self.sim.data.site_xpos[self.sim.model.site_name2id(name)].copy()

    def site_half_size(self, name: str) -> np.ndarray:
        return self.sim.model.site_size[self.sim.model.site_name2id(name)][:2].copy()

    def is_site(self, name: str) -> bool:
        try:
            self.sim.model.site_name2id(name)
            return True
        except Exception:
            return False

    def predicate(self, pred: str, a: str, b: str) -> bool:
        return bool(self.env._eval_predicate([pred.lower(), a, b]))

    # -- 夹爪 -------------------------------------------------------------------
    def gripper_geoms(self) -> list[int]:
        m = self.sim.model
        return [m.geom_name2id(g) for g in self.env.robots[0].gripper.contact_geoms]

    def gripper_body_points_local(self, site: int) -> np.ndarray:
        """手掌 + 手指碰撞网格点云，表示在夹爪 site 坐标系中。"""
        m, d = self.sim.model, self.sim.data
        bodies = {b for b in range(m.nbody) if (m.body_id2name(b) or "").startswith(("robot0_right_hand", "gripper0_"))}
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_type[g] == MESH
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]
        pts = self._geom_points(geoms)
        Rs, ps = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
        return (pts - ps) @ Rs

    def finger_axis_xy(self) -> np.ndarray:
        m, d = self.sim.model, self.sim.data
        v = (d.body_xpos[m.body_name2id("gripper0_leftfinger")] - d.body_xpos[m.body_name2id("gripper0_rightfinger")])[:2]
        return v / np.linalg.norm(v)
