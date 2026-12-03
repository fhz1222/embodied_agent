from skills.contract import (FAILURE_CLASS, SPECS, BaseSkillSet, ErrorCode, ExecutionStatus, SkillHooks,
                             SkillResult)
from skills.fake.fake import FakeSkillSet, FakeWorld


def make(per_skill=None, hooks=None):
    world = FakeWorld(at={"red_mug": "table", "white_mug": "table"}, locations=["left_plate", "right_plate"])
    return FakeSkillSet(world, per_skill, hooks), world


def test_every_error_code_has_failure_class():
    assert set(FAILURE_CLASS) == set(ErrorCode)


def test_specs_declare_required_fields():
    for s in SPECS.values():
        assert s.timeout_steps > 0
        assert ErrorCode.SIM_ERROR in s.error_codes


def test_pick_place_flow():
    sk, world = make()
    r1 = sk.call("pick", obj="red_mug")
    r2 = sk.call("place", target="left_plate")
    assert r1.ok and r2.ok
    assert world.at["red_mug"] == "left_plate"
    assert r1.skill_execution_id != r2.skill_execution_id
    assert r2.observation_id is not None


def test_unknown_symbol_rejected():
    sk, _ = make()
    r = sk.call("pick", obj="green_mug")
    assert r.execution_status is ExecutionStatus.REJECTED and r.error_code is ErrorCode.UNKNOWN_SYMBOL


def test_location_is_not_an_object():
    sk, _ = make()
    assert sk.call("pick", obj="left_plate").error_code is ErrorCode.UNKNOWN_SYMBOL


def test_invalid_skill_or_args():
    sk, _ = make()
    assert sk.call("fly", obj="red_mug").error_code is ErrorCode.INVALID_ARGUMENT
    assert sk.call("pick", target="red_mug").error_code is ErrorCode.INVALID_ARGUMENT
    assert sk.call("pick", obj=[0.1, 0.2]).error_code is ErrorCode.UNKNOWN_SYMBOL   # 坐标不是合法参数


def test_preconditions():
    sk, _ = make()
    assert sk.call("place", target="left_plate").error_code is ErrorCode.NOT_HOLDING
    sk.call("pick", obj="red_mug")
    assert sk.call("pick", obj="white_mug").error_code is ErrorCode.ALREADY_HOLDING


def test_scripted_failures_and_drop():
    sk, world = make({"place": [ErrorCode.OBJECT_DROPPED]})
    sk.call("pick", obj="red_mug")
    r = sk.call("place", target="left_plate")
    assert r.execution_status is ExecutionStatus.FAILED and r.error_code is ErrorCode.OBJECT_DROPPED
    assert sk.held is None and world.at["red_mug"] == "table"


def test_hook_can_inject_skill_failure():
    class Fail(SkillHooks):
        def on_skill_start(self, skill, args):
            return ErrorCode.TRANSIENT if skill == "pick" else None
    sk, world = make(hooks=Fail())
    r = sk.call("pick", obj="red_mug")
    assert r.error_code is ErrorCode.TRANSIENT and world.at["red_mug"] == "table"


def test_implementation_exception_becomes_sim_error():
    class Broken(BaseSkillSet):
        def _observe(self):
            return "o"

        def _pick(self, obj):
            raise RuntimeError("内部细节：qpos=[0.1, 0.2]")
    r = Broken(["a"], ["b"]).call("pick", obj="a")
    assert r.error_code is ErrorCode.SIM_ERROR
    assert "qpos" not in str(r.to_dict())      # 异常文字不进入结果
    sk = Broken(["a"], ["b"])
    sk.call("pick", obj="a")
    assert "RuntimeError" in sk.last_debug["exception"]   # 但 traceback 留给 Evaluator 侧记录


def test_result_serializes_without_enums():
    sk, _ = make()
    d = sk.call("observe").to_dict()
    assert d["execution_status"] == "completed" and d["error_code"] is None
    assert isinstance(SkillResult(**{**d, "execution_status": ExecutionStatus.COMPLETED}).ok, bool)


def test_skill_error_pickles():
    import pickle
    from skills.contract import SkillError
    e = pickle.loads(pickle.dumps(SkillError(ExecutionStatus.FAILED, ErrorCode.BLOCKED)))
    assert e.status is ExecutionStatus.FAILED and e.code is ErrorCode.BLOCKED
