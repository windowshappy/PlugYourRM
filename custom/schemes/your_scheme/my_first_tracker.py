# custom/schemes/your_scheme/my_first_tracker.py
"""docs/writing_your_tracker.md 里的"最小可跑 Tracker"例子，保留作对照。

它和 your_tracker.py 的区别有三处，正好是新手最容易漏的三课：
    1. 不补偿弹道 —— 直接把观测点当瞄点。子弹飞过去要时间，重力会把它往下拽：
       1.5 m 和 6 m 实测都是 0 中（前者偏低约 3 cm 已超出小板半高，
       后者偏低约 30 cm）；3 m 勉强能中，但首中明显更慢。
    2. 角度原点用**云台中心**而不是枪口 —— 二者差约 20 cm。
       近距离时这个偏移占的距离比例很大，直接把弹道抬飞。
    3. 无脑 fire=True —— 云台还在扫的时候就扣扳机，前几发必然是空枪。

想亲眼看差别：选择界面里对比 `my_first` 和 `yours` 两行，或者
    python3 tools/headless_check.py --tracker my_first --distance 6
"""
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.bus import public_bus
from core.bus.dataflow import Prediction, ShotSolution
from core.bus.messages import PublicMessages
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker


@register_tracker("my_first")
class MyFirstTracker(Tracker):
    description = "文档最小例子：直瞄不补弹道（6 m 实测全脱靶）"

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()

    def step(self, obs, self_state):
        # 1) 没有观测？什么都不发。
        #    不发指令 = 云台维持上一帧的目标角度，而不是归位。
        if obs is None or not obs.obs_armors:
            return []

        # 2) 挑一块板 —— 这里就挑"第一块"。
        #    这是本项目最大的一个陷阱，所以故意留在这里当反面教材：
        #    观测**不带身份**，这一帧的 obs_armors[0] 和上一帧的 obs_armors[0]
        #    很可能是两块不同的板（甚至不同车）。多目标时云台会来回跳，
        #    而单目标静止时又"看起来没事"，很难发现。
        #    your_tracker.py 用"离画面中心最近"至少保证了单帧判断是确定性的。
        armor = obs.obs_armors[0]

        # 3) 按 entity_type 分类：平台只认 三类目标
        if armor.entity_type == EntityType.Rune:
            tt = TargetType.RUNE
        elif armor.entity_type == EntityType.Outpost:
            tt = TargetType.OUTPOST
        else:
            tt = TargetType.ROBOT

        # 4) 直接拿观测位置当预测（先不做提前量）。
        #    动目标在这里就会开始偏：没有速度估计，瞄的永远是"它刚才在哪"。
        pred = Prediction(
            target_type=tt,
            center=armor.rel_pos.copy(),
            armors=[armor.rel_pos.copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )

        # 5) 发 ShotSolution —— 这一步才让云台真的动起来。
        #    角度直接用"位置向量"反三角算，不经过弹道解算。
        aim = np.asarray(armor.rel_pos, float)
        # G 系下 rel_pos 已经是相对云台中心；W 系下要先减 gimbal.pos
        if self.frame == "W":
            aim = aim - np.asarray(self_state.gimbal.pos, float)
        dx, dy, dz = aim
        # 注意：这里的原点其实是**云台中心**，不是枪口。两者差约 20 cm，
        # 近距离（1~2 m）时这个偏差足够让子弹从板的上方飞过去。
        yaw = math.atan2(dy, dx)
        pitch_up = math.atan2(dz, math.hypot(dx, dy))
        solution = ShotSolution(
            yaw=yaw,
            pitch=pitch_up,
            # 无脑开火：不判云台是否到位。云台还在转的前几发必然是空枪。
            fire=True,
            fire_mode="auto",
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        return [pred]
