"""Agent 可见的观测：只放行相机图像和机器人自身状态（方案第五节）。

LIBERO 默认观测带所有物体的 *_pos、*_quat 和 object-state，必须按白名单过滤，不能用黑名单。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIO_PREFIX = "robot0_"


def filter_obs(raw: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """原始观测 → (图像, 本体状态)。图像翻转为正向（MuJoCo 渲染是上下颠倒的）。"""
    images = {k: np.ascontiguousarray(raw[k][::-1]) for k in CAMERA_KEYS if k in raw}
    proprio = {k: np.asarray(v).copy() for k, v in raw.items()
               if k.startswith(PROPRIO_PREFIX) and k not in CAMERA_KEYS}
    return images, proprio


@dataclass(frozen=True)
class Observation:
    observation_id: str
    step: int
    images: dict[str, np.ndarray]
    proprio: dict[str, np.ndarray]
    meta: dict = field(default_factory=dict)   # 只放非特权信息，如时间戳

    def keys(self) -> list[str]:
        return [*self.images, *self.proprio]
