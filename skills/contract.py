"""Skill Contract 与 SkillResult（方案 4.2）。

三种技能实现（Fake / 瞬移 / Oracle 脚本）都继承 BaseSkillSet，上层代码不随实现切换而改变。

约定：
- 参数只用符号名称（物体名、位置名），技能不接收也不返回坐标（方案 5.1）。
- 错误只用 ErrorCode 表达，不把仿真内部信息拼进文字。
- SkillResult 只表示 Execution Success（技能程序是否正常执行完毕），
  不代表 Verification Success 或 Ground Truth Success。
"""

from __future__ import annotations

import enum
import itertools
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable


class ExecutionStatus(str, enum.Enum):
    COMPLETED = "completed"   # 程序正常执行完毕
    FAILED = "failed"         # 执行中发现失败（如没夹住、搬运中掉落）
    TIMEOUT = "timeout"       # 超过步数上限
    REJECTED = "rejected"     # 执行前拒绝：参数非法、前置条件不满足、找不到安全方案


class ErrorCode(str, enum.Enum):
    """故障类型，按方案 4.4 归类（见 FAILURE_CLASS）。"""

    TRANSIENT = "transient"                      # 临时执行失败（含注入的软件层故障）
    GRASP_FAILED = "grasp_failed"                # 夹爪闭合后没有夹住物体
    OBJECT_DROPPED = "object_dropped"            # 搬运途中物体脱手
    NOT_HOLDING = "not_holding"                  # place 时手里没有物体
    ALREADY_HOLDING = "already_holding"          # pick 时手里已有物体
    BLOCKED = "blocked"                          # 所有候选动作都会碰到邻近物体
    UNKNOWN_SYMBOL = "unknown_symbol"            # 物体或位置名不存在
    INVALID_ARGUMENT = "invalid_argument"        # 技能名或参数不合法
    UNREACHABLE = "unreachable"                  # 目标不可达
    TIMEOUT = "timeout"                          # 超时
    SIM_ERROR = "sim_error"                      # 仿真器异常：回合应标记为无效


# 方案 4.4 的故障分类，Recovery 按此选择恢复方式
FAILURE_CLASS = {
    ErrorCode.TRANSIENT: "临时执行失败",
    ErrorCode.GRASP_FAILED: "临时执行失败",
    ErrorCode.TIMEOUT: "临时执行失败",
    ErrorCode.OBJECT_DROPPED: "物体滑落",
    ErrorCode.NOT_HOLDING: "前置条件不满足",
    ErrorCode.ALREADY_HOLDING: "前置条件不满足",
    ErrorCode.BLOCKED: "前置条件不满足",
    ErrorCode.UNKNOWN_SYMBOL: "目标不存在",
    ErrorCode.INVALID_ARGUMENT: "前置条件不满足",
    ErrorCode.UNREACHABLE: "目标不可达",
    ErrorCode.SIM_ERROR: "仿真器异常",
}


class ParamType(str, enum.Enum):
    OBJECT = "object"         # 可抓取物体
    LOCATION = "location"     # 放置位置：容器、盘子、桌面区域


@dataclass(frozen=True)
class SkillSpec:
    """技能声明：输入参数、前置条件、预期效果、超时、可能的错误、是否允许重试。"""

    name: str
    params: dict[str, ParamType]
    preconditions: tuple[str, ...]
    effects: tuple[str, ...]
    timeout_steps: int
    error_codes: tuple[ErrorCode, ...]
    retryable: bool


SPECS: dict[str, SkillSpec] = {
    s.name: s
    for s in [
        SkillSpec("observe", {}, (), ("产生一条新观测",), 1, (ErrorCode.SIM_ERROR,), True),
        SkillSpec(
            "move", {"target": ParamType.LOCATION}, (),
            ("末端位于目标上方",), 600,
            (ErrorCode.UNKNOWN_SYMBOL, ErrorCode.UNREACHABLE, ErrorCode.TIMEOUT, ErrorCode.SIM_ERROR), True,
        ),
        SkillSpec(
            "pick", {"obj": ParamType.OBJECT}, ("手中没有物体",),
            ("物体被夹起并离开支撑面",), 1500,
            (ErrorCode.UNKNOWN_SYMBOL, ErrorCode.ALREADY_HOLDING, ErrorCode.BLOCKED, ErrorCode.UNREACHABLE,
             ErrorCode.GRASP_FAILED, ErrorCode.TRANSIENT, ErrorCode.TIMEOUT, ErrorCode.SIM_ERROR), True,
        ),
        SkillSpec(
            "place", {"target": ParamType.LOCATION}, ("手中有物体",),
            ("手中物体位于目标位置并直立，夹爪已松开",), 1500,
            (ErrorCode.UNKNOWN_SYMBOL, ErrorCode.NOT_HOLDING, ErrorCode.OBJECT_DROPPED, ErrorCode.BLOCKED,
             ErrorCode.UNREACHABLE, ErrorCode.TRANSIENT, ErrorCode.TIMEOUT, ErrorCode.SIM_ERROR), True,
        ),
    ]
}


@dataclass
class SkillResult:
    skill_execution_id: str
    skill: str
    args: dict[str, str]
    execution_status: ExecutionStatus
    error_code: ErrorCode | None
    observation_id: str | None          # 执行后的观测
    execution_time: float
    action_count: int

    @property
    def ok(self) -> bool:
        return self.execution_status is ExecutionStatus.COMPLETED

    def to_dict(self) -> dict:
        d = asdict(self)
        d["execution_status"] = self.execution_status.value
        d["error_code"] = self.error_code.value if self.error_code else None
        return d


class SkillError(Exception):
    """技能实现内部用：抛出即结束本次调用，BaseSkillSet 把它转成 SkillResult。"""

    def __init__(self, status: ExecutionStatus, code: ErrorCode):
        super().__init__(code.value)
        self.status, self.code = status, code

    def __reduce__(self):                       # 能跨进程传递（默认的 pickle 会按 args 重建，参数对不上）
        return SkillError, (self.status, self.code)


class SkillHooks:
    """技能执行过程中的回调点，由 Evaluator 的故障注入器实现。

    技能只在固定位置调用这些方法，不知道注入计划的内容；默认实现什么也不做。
    """

    def on_skill_start(self, skill: str, args: dict[str, str]) -> ErrorCode | None:
        """返回非 None 表示本次调用在软件层直接失败（注入“技能调用直接失败”）。"""
        return None

    def on_stage(self, skill: str, stage: str, obj: str | None) -> None:
        """技能进入某个阶段：pre_grasp / grasped / transport / release / done。"""

    def on_step(self, skill: str, stage: str, progress: float) -> None:
        """每个仿真步调用一次；progress 是当前阶段的进度（0～1，搬运阶段按路程计）。"""


class BaseSkillSet:
    """公共流程：参数校验、ID 分配、计时、异常转错误码。子类实现 _observe/_move/_pick/_place。"""

    specs = SPECS

    def __init__(self, objects: list[str], locations: list[str], hooks: SkillHooks | None = None):
        self.objects, self.locations = list(objects), list(locations)
        self.hooks = hooks or SkillHooks()
        self.held: str | None = None
        self.action_count = 0
        self._seq = itertools.count()
        self._run_id = uuid.uuid4().hex[:8]
        # 本次调用的调试信息（候选抓取、落点余量、内部异常 traceback）。
        # 只写进 Evaluator 侧的回合记录，不进入 SkillResult，Agent 看不到。
        self.last_debug: dict = {}

    # -- 子类实现 ---------------------------------------------------------------
    def _observe(self) -> str: raise NotImplementedError          # noqa: E704
    def _move(self, target: str) -> None: raise NotImplementedError  # noqa: E704
    def _pick(self, obj: str) -> None: raise NotImplementedError      # noqa: E704
    def _place(self, target: str) -> None: raise NotImplementedError  # noqa: E704

    # -- 公共入口 ---------------------------------------------------------------
    def call(self, skill: str, **args: str) -> SkillResult:
        t0, n0 = time.time(), self.action_count
        sid = f"{self._run_id}-{next(self._seq):04d}"
        status, code, ret = ExecutionStatus.COMPLETED, None, None
        self.last_debug = {}
        try:
            self._validate(skill, args)
            injected = self.hooks.on_skill_start(skill, dict(args))
            if injected is not None:
                raise SkillError(ExecutionStatus.FAILED, injected)
            fn: Callable = getattr(self, f"_{skill}")
            ret = fn(**args)
            if self.action_count - n0 > self.specs[skill].timeout_steps:
                raise SkillError(ExecutionStatus.TIMEOUT, ErrorCode.TIMEOUT)
        except SkillError as e:
            status, code = e.status, e.code
        except Exception:                       # 仿真器或实现内部异常：不把异常文字传给 Agent
            status, code = ExecutionStatus.FAILED, ErrorCode.SIM_ERROR
            self.last_debug["exception"] = traceback.format_exc()   # 区分代码 bug 与仿真器故障
        if skill == "observe" and status is ExecutionStatus.COMPLETED:
            obs_id = ret
        else:
            obs_id = self._safe_observe()       # 无论成败，都附上执行后的观测
        return SkillResult(sid, skill, dict(args), status, code, obs_id,
                           round(time.time() - t0, 3), self.action_count - n0)

    def _safe_observe(self) -> str | None:
        try:
            return self._observe()
        except Exception:
            return None

    def _validate(self, skill: str, args: dict[str, str]) -> None:
        spec = self.specs.get(skill)
        if spec is None or set(args) != set(spec.params):
            raise SkillError(ExecutionStatus.REJECTED, ErrorCode.INVALID_ARGUMENT)
        for name, ptype in spec.params.items():
            pool = self.objects if ptype is ParamType.OBJECT else self.locations
            if not isinstance(args[name], str) or args[name] not in pool:
                raise SkillError(ExecutionStatus.REJECTED, ErrorCode.UNKNOWN_SYMBOL)
        if skill == "pick" and self.held is not None:
            raise SkillError(ExecutionStatus.REJECTED, ErrorCode.ALREADY_HOLDING)
        if skill == "place" and self.held is None:
            raise SkillError(ExecutionStatus.REJECTED, ErrorCode.NOT_HOLDING)
