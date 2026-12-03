"""LIBERO 集成测试（conda 环境 libero；约 1 分钟）。"""

import numpy as np
import pytest

from evaluator.tasks.dev import DEV_TASKS, HARD_TASKS

pytestmark = pytest.mark.libero


@pytest.fixture(scope="module")
def s5():
    from env.adapter import EnvironmentAdapter
    ad = EnvironmentAdapter(DEV_TASKS["s5_red_left_white_right"], render=True, size=64)
    yield ad
    ad.close()


def test_observation_is_whitelisted(s5):
    ob = s5.reset(0, "t-obs")
    assert set(ob.images) == {"agentview_image", "robot0_eye_in_hand_image"}
    assert all(k.startswith("robot0_") for k in ob.proprio)
    assert ob.images["agentview_image"].shape == (64, 64, 3)
    assert s5.get_observation(ob.observation_id) is ob


def test_reset_rebuilds_model_and_settles(s5):
    s5.reset(0, "t-a")
    m1 = s5.sim.sim.model
    s5.reset(0, "t-b")
    assert s5.sim.sim.model is not m1          # LIBERO 每次 reset 重建模型：不能缓存引用
    sa = s5.privileged
    for n in sa.object_names():                # 稳定后物体不再穿插桌面（官方初始状态约 15 mm 穿插）
        assert sa.penetration(n) > -0.005


def test_custom_goal_is_loaded(s5):
    s5.reset(0, "t-goal")
    goal = s5.sim.env.parsed_problem["goal_state"]
    assert ["on", "red_coffee_mug_1", "plate_1"] in goal and ["on", "porcelain_mug_1", "plate_2"] in goal
    assert s5.sim.raw.language_instruction == DEV_TASKS["s5_red_left_white_right"].instruction


def test_oracle_episode_succeeds(s5):
    from evaluator.runner import run_episode
    rec = run_episode(s5, 1)
    assert rec["gt"]["success"] and rec["reported_complete"] and not rec["invalid"]
    assert all(s["gt_effect"] for s in rec["steps"])


def test_slip_fault_detected_and_retried(s5):
    """滑落按搬运进度触发、被夹爪开度发现，并触发整对重试。

    不要求最终成功：这个回合杯子掉落后侧躺，按“直立杯子”规划的杯沿抓取能夹起但放下仍是倒的
    （place 执行成功、真实失败），需要 Pick 按物体朝向选抓法（Phase 1 待办）。
    """
    from evaluator.runner import run_episode
    rec = run_episode(s5, 2, fault_kinds=["slip"], fault_seed=0, retries=2)
    ev = [e for e in rec["fault_events"] if e["effective"]]
    assert ev and 0.3 <= ev[0]["progress"] <= 0.75
    drops = [s for s in rec["steps"] if s["error_code"] == "object_dropped"]
    assert drops and drops[0]["gt_effect"] is False
    assert any(s["attempt"] > 0 for s in rec["steps"])


def test_skill_fail_fault(s5):
    from evaluator.runner import run_episode
    rec = run_episode(s5, 3, fault_kinds=["skill_fail"], fault_seed=1, retries=0)
    assert rec["steps"][-1]["error_code"] == "transient" and not rec["reported_complete"]
    assert not rec["gt"]["success"]


def test_teleport_place_on_plate(s5):
    from evaluator.runner import run_episode
    rec = run_episode(s5, 4, kind="teleport")
    assert rec["gt"]["success"], rec["gt"]


def test_two_slips_restore_original_friction(s5):
    from evaluator.faults.injector import FaultInjector
    s5.reset(0, "t-slip2")
    sa = s5.privileged
    inj = FaultInjector(s5, [])
    geoms = list(sa.geoms("red_coffee_mug_1", collision_only=False)) + sa.gripper_geoms()
    f0 = sa.sim.model.geom_friction[geoms].copy()
    inj._start_slip("red_coffee_mug_1")
    inj._start_slip("red_coffee_mug_1")         # 第二次不能把已经降低的摩擦力当成原值
    inj.detach()
    assert np.allclose(sa.sim.model.geom_friction[geoms], f0)


def test_teleport_blocked_restores_pose(s5):
    from skills.contract import ErrorCode
    from skills.teleport.teleport import TeleportSkillSet
    s5.reset(0, "t-tp-block")
    sa = s5.privileged
    sk = TeleportSkillSet(s5)
    # 把红杯子瞬移到白杯子所在位置：必然穿插，应拒绝并还原
    white = sa.pos("porcelain_mug_1")
    tp = sa.points("plate_1")
    plate = (tp[:, :2].min(0) + tp[:, :2].max(0)) / 2         # 瞬移 place 的落点：盘子包围盒中心
    sk.variant["offset_xy"] = tuple(white[:2] - plate)
    q0 = sa.qpos("red_coffee_mug_1")
    sk.call("pick", obj="red_mug")
    r = sk.call("place", target="left_plate")
    assert r.error_code is ErrorCode.BLOCKED
    assert np.allclose(sa.qpos("red_coffee_mug_1"), q0, atol=1e-6)


def test_unknown_object_rejected(s5):
    from skills.contract import ErrorCode
    from skills.scripted.oracle import OracleSkillSet
    s5.reset(5, "t-unknown")
    r = OracleSkillSet(s5).call("pick", obj="green_mug")
    assert r.error_code is ErrorCode.UNKNOWN_SYMBOL and r.action_count == 0


def test_region_place_upright():
    """放到桌面区域：落点要避开盘沿，物体必须直立（可行性测试中直接放区域中心会倒）。"""
    from env.adapter import EnvironmentAdapter
    from evaluator.runner import run_episode
    ad = EnvironmentAdapter(HARD_TASKS["s6_mug_right_area"], render=False)
    try:
        oks = [run_episode(ad, i)["gt"]["success"] for i in (0, 1)]   # 这两个初始状态以前都倒
    finally:
        ad.close()
    assert all(oks)
