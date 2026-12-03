"""不需要仿真的单元测试：观测白名单、几何规划、统计、任务定义。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from env.observation import filter_obs
from evaluator.stats import mcnemar_exact, wilson
from evaluator.tasks import DEV_INITS, TEST_INITS
from evaluator.tasks.dev import ALL_TASKS
from skills.scripted.geometry import MAX_OPEN, collides, free_spot, grasp_candidates, yaw_rot


# -- 观测白名单 ------------------------------------------------------------------
def test_filter_obs_whitelist():
    raw = {
        "agentview_image": np.zeros((4, 4, 3)), "robot0_eye_in_hand_image": np.zeros((4, 4, 3)),
        "robot0_eef_pos": np.zeros(3), "robot0_gripper_qpos": np.zeros(2),
        "alphabet_soup_1_pos": np.ones(3), "alphabet_soup_1_quat": np.ones(4), "object-state": np.ones(10),
        "basket_1_to_robot0_eef_pos": np.ones(3),
    }
    images, proprio = filter_obs(raw)
    assert set(images) == {"agentview_image", "robot0_eye_in_hand_image"}
    assert set(proprio) == {"robot0_eef_pos", "robot0_gripper_qpos"}


# -- 几何 ------------------------------------------------------------------------
def box_points(center, size, yaw=0.0):
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2
    return corners @ R.from_rotvec([0, 0, yaw]).as_matrix().T + center


def test_grasp_closes_along_short_axis():
    pts = box_points([0, 0, 0.02], [0.08, 0.04, 0.04], yaw=np.pi / 6)
    (g, close), *_ = grasp_candidates(pts, is_mug=False)
    short = R.from_rotvec([0, 0, np.pi / 6]).as_matrix()[:2, 1]
    assert abs(abs(close @ short) - 1) < 1e-6
    assert np.allclose(g[:2], 0, atol=1e-6)


def test_too_wide_object_has_no_candidates():
    assert grasp_candidates(box_points([0, 0, 0.02], [MAX_OPEN + 0.02] * 2 + [0.04]), is_mug=False) == []


def test_yaw_rot_aligns_fingers():
    down = R.from_euler("x", 180, degrees=True)
    for close in ([1.0, 0.0], [0.6, 0.8], [-0.8, 0.6]):
        rot = yaw_rot(down, np.array([0.0, 1.0]), np.array(close))
        rel = rot * down.inv()                                   # 相对竖直向下姿态绕 z 的转动
        finger = rel.apply([0.0, 1.0, 0.0])[:2]
        assert abs(abs(finger @ np.array(close)) - 1) < 1e-6     # 两指连线对准闭合方向
        assert abs(rel.magnitude()) <= np.pi / 2 + 1e-9           # 取 ±90° 以内的解


def test_collides_detects_neighbor_under_gripper():
    grip = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.01, 0.01) for z in (0.0, 0.1)])
    rot = R.identity()
    near = box_points([0.04, 0, 0.05], [0.02, 0.02, 0.1])
    far = box_points([0.3, 0, 0.05], [0.02, 0.02, 0.1])
    assert collides(grip, rot, np.array([0, 0, 0.02]), near)
    assert not collides(grip, rot, np.array([0, 0, 0.02]), far)


def dense_box(center, size, n=11):
    """长方体表面的密集点（真实物体点云是网格顶点，不只是 8 个角）。"""
    g = np.linspace(-0.5, 0.5, n)
    pts = np.array([[x, y, z] for x in g for y in g for z in g])
    return pts * np.asarray(size) + center


def test_free_spot_moves_away_from_obstacle():
    obstacle = dense_box([0.0, -0.045, 0.02], [0.1, 0.04, 0.04])        # 伸进区域的“盘沿”，正中放不下
    xy, clear = free_spot(np.array([0, 0, 0]), np.array([0.04, 0.04]), obstacle, radius=0.03, table_z=0.0)
    assert xy[1] > 0.01 and clear > 0


def test_free_spot_keeps_center_when_clear_enough():
    obstacle = dense_box([0.0, -0.08, 0.02], [0.1, 0.04, 0.04])
    xy, clear = free_spot(np.array([0, 0, 0]), np.array([0.04, 0.04]), obstacle, radius=0.03, table_z=0.0)
    assert np.allclose(xy, 0, atol=1e-9) and clear >= 0.01


def test_free_spot_edge_preference_for_containers():
    empty = np.zeros((0, 3))
    xy, _ = free_spot(np.array([0, 0, 0]), np.array([0.03, 0.03]), empty, radius=0.03, table_z=0.0, prefer="edge")
    assert np.allclose(np.abs(xy), 0.03)                                  # 空容器：第一件放角落


# -- 统计 ------------------------------------------------------------------------
def test_wilson_known_values():
    lo, hi = wilson(50, 50)
    assert abs(lo - 0.9287) < 1e-3 and hi == 1.0
    lo, hi = wilson(99, 100)
    assert abs(lo - 0.9455) < 1e-3


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01


# -- 任务定义 --------------------------------------------------------------------
def test_inits_split_disjoint():
    assert not set(DEV_INITS) & set(TEST_INITS) and len(DEV_INITS) + len(TEST_INITS) == 50


@pytest.mark.parametrize("tid", list(ALL_TASKS))
def test_task_goal_uses_scene_symbols(tid):
    t = ALL_TASKS[tid]
    goal = t.bddl_goal()
    assert goal.startswith("(And ") and goal.count("(") == goal.count(")")
    pub = t.public()
    assert set(o for o, _ in t.goals) <= set(pub.objects)
    assert not hasattr(pub, "goals")          # Agent 看不到 Ground Truth 目标


def test_replace_block():
    from env.libero_sim import _replace_block
    text = "(define (:goal (And (On a b) (In c d))) (:language old words))"
    out = _replace_block(_replace_block(text, "(:goal", "(:goal (And (On x y)))"), "(:language", "(:language new)")
    assert out == "(define (:goal (And (On x y))) (:language new))"


def test_write_custom_bddl_leaves_no_temp_files(tmp_path, monkeypatch):
    import env.libero_sim as ls
    monkeypatch.setattr(ls, "CACHE", tmp_path)
    base = tmp_path / "base.bddl"
    base.write_text("(define (:goal (And (On a b))) (:language old))")
    out = ls.write_custom_bddl(base, "t", "new words", "(And (On x y))")
    assert "(On x y)" in out.read_text() and "new words" in out.read_text()
    assert [p.name for p in out.parent.iterdir()] == ["t.bddl"]
