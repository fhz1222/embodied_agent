"""Phase 0 自定义任务：两个方块分别搬到左、右目标区域（方案 2.1 的首版任务雏形）。

场景：红、蓝两个方块随机放在桌面中部；桌面两侧画出 left_zone / right_zone 两块
纯视觉区域（不参与碰撞）。“左 / 右”以固定相机 agentview 的画面为准。

ObjProbe 与 check_task 只给脚本技能和 Evaluator 用（读真实状态）。
"""

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_geom
from robosuite.utils.placement_samplers import UniformRandomSampler

# agentview 相机在桌子 +x 一侧朝 -x 看，画面左边是世界 -y
ZONES = {
    "left_zone": {"center": np.array([0.0, -0.22]), "half": np.array([0.07, 0.07]), "rgba": [0.2, 0.6, 1.0, 0.35]},
    "right_zone": {"center": np.array([0.0, 0.22]), "half": np.array([0.07, 0.07]), "rgba": [1.0, 0.8, 0.2, 0.35]},
}
OBJECTS = {"red_cube": [0.85, 0.1, 0.1, 1], "blue_cube": [0.1, 0.25, 0.9, 1]}


class SortCubes(ManipulationEnv):
    def __init__(self, robots="Panda", table_full_size=(0.8, 0.8, 0.05), **kwargs):
        self.table_full_size = table_full_size
        self.table_offset = np.array((0, 0, 0.8))
        self.objects = {}
        super().__init__(robots=robots, **kwargs)

    def reward(self, action=None):
        return 0.0

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](self.table_full_size[0]))

        arena = TableArena(table_full_size=self.table_full_size, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        top = self.table_offset[2]
        for name, z in ZONES.items():
            arena.worldbody.append(new_geom(
                name=name, type="box", size=[*z["half"], 0.0005],
                pos=[*z["center"], top + 0.0006], rgba=z["rgba"],
                contype=0, conaffinity=0, group=1,
            ))

        self.objects = {
            name: BoxObject(name=name, size_min=[0.020] * 3, size_max=[0.022] * 3,
                            rgba=rgba, rng=self.rng)
            for name, rgba in OBJECTS.items()
        }
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler", mujoco_objects=list(self.objects.values()),
            x_range=[-0.12, 0.12], y_range=[-0.10, 0.10], rotation=None,
            ensure_object_boundary_in_range=False, ensure_valid_placement=True,
            reference_pos=self.table_offset, z_offset=0.01, rng=self.rng,
        )
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot],
            mujoco_objects=list(self.objects.values()),
        )

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            for pos, quat, obj in self.placement_initializer.sample().values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(pos), np.array(quat)]))

    def _check_success(self):
        return False


class ObjProbe:
    """对单个物体的特权读写，接口与 test_set_pose.CubeProbe 相同。"""

    def __init__(self, env, name):
        sim = env.sim
        obj = env.objects[name]
        self.env, self.sim, self.name = env, sim, name
        self.joint = obj.joints[0]
        self.body = sim.model.body_name2id(obj.root_body)
        self.geoms = {sim.model.geom_name2id(g) for g in obj.contact_geoms}
        self.half = np.array(obj.size)
        self.rest_z = env.table_offset[2] + self.half[2]
        r = env.robots[0]
        names = r.robot_model.contact_geoms + r.gripper["right"].contact_geoms
        self.robot_geoms = {sim.model.geom_name2id(n) for n in names}

    def pos(self):
        return self.sim.data.body_xpos[self.body].copy()

    def quat_wxyz(self):
        return self.sim.data.get_joint_qpos(self.joint)[3:].copy()

    def tilt_deg(self):
        z_axis = self.sim.data.body_xmat[self.body].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(z_axis[2], -1, 1))))

    def touches_robot(self):
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.geoms and pair & self.robot_geoms:
                return True
        return False


def in_zone(probe, zone, tol_z=0.005, tol_tilt=10.0):
    """物体是否“放好”在区域内：中心在区域范围内、落在桌面上、没倾倒、没被夹着。"""
    z = ZONES[zone]
    p = probe.pos()
    inside = bool(np.all(np.abs(p[:2] - z["center"]) <= z["half"]))
    resting = abs(p[2] - probe.rest_z) < tol_z and probe.tilt_deg() < tol_tilt
    return inside and resting and not probe.touches_robot()


def check_task(env, goals):
    """Evaluator：goals = {"red_cube": "left_zone", ...}，返回每个子目标是否达成。"""
    return {obj: in_zone(ObjProbe(env, obj), zone) for obj, zone in goals.items()}
