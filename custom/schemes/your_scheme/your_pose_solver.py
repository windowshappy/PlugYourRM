# custom/schemes/your_scheme/your_pose_solver.py
"""你的位姿解算：一帧检测进，一帧观测出。

契约（core/interfaces/pose_solver.py）：
    输入     DetectionFrame（只有像素）+ SelfState（相机内参、相机/云台位姿）
    输出     Observation，每块看到的板一条 ArmorObservation

solve() 只做三件事，顺序不能换：
    1. 符（圆靶）没有"板面"可解 —— detection.center 已经是世界系靶心，换算一下直接透传
    2. 装甲板：四角像素 -> 单板 PnP -> 得到 C' 系下的位姿
    3. C' -> G（frame="W" 时再接一段 G -> W）

为什么是三步、而不是"PnP 直接给出 G 系位姿"：
    PnP 只认识像素和相机内参，它能在哪个系里求解，取决于你告诉它"相机相对绝对系怎么转"。
    这里告诉它的是相机在世界系里的姿态，所以出口是 C'（方向与绝对系一致、原点在相机）。
    既然方向已经一致，C' -> G 就**只剩一个平移**，不必再乘旋转矩阵。
    这就是下面 abs_camera_to_gimbal 传 np.eye(3) 的原因，不是偷懒。

坐标系约定（详见 docs/coordinate_systems.md）：
    - C' 与 G 方向一致，只差平移 camera_pos_gimbal = camera.pos - gimbal.pos
    - G 的原点是**云台中心**，不是底盘中心；写错这一条，近距离会差几厘米
    - frame="G" 时 rel_pos 相对云台；frame="W" 时 rel_pos 是绝对坐标
"""
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.algorithms.math.transform import abs_camera_to_gimbal, gimbal_to_world, rpy_to_R
from core.bus.dataflow import ArmorObservation, Observation
from core.entities.property.entity_types import EntityType
from core.interfaces.pose_solver import PoseSolver, register_pose_solver
from custom.components.armor_solvers import get_solver


@register_pose_solver("yours")
class YourPoseSolver(PoseSolver):
    description = "单板 PnP：四角像素 -> C' 位姿 -> G/W 观测"

    def __init__(self):
        # 观测出口坐标系是全局配置：G（云台）或 W（世界）。
        # 这里提前读一次并校验——配错了要在启动时就炸，
        # 而不是打了一整场才发现所有坐标都偏了一个云台位置。
        self.frame = str(cfg.sim.frame).upper()
        if self.frame not in ("G", "W"):
            raise ValueError(f"sim.frame 必须是 'G' 或 'W'，实得 {self.frame!r}")

        # 单板 PnP 是可替换组件（目前只有 ippe）。从配置取，方便以后换算法不改方案代码。
        self.solver = get_solver(cfg.sim.pnp_method)

        # 板面安装俯仰：车板向上抬、前哨板向下倾（配置里写的是度，这里换成弧度）。
        # 它的作用有两个：
        #   1) 消歧 —— 正面看一块平板时，PnP 会解出"两个都合理"的位姿（法向翻转），
        #      把已知的安装角当先验传进去，能把错的那个解排掉；
        #   2) 基准 —— 解出来的 rpy 里，pitch 分量就是围绕这个安装角的偏差，
        #      后面判断"板是否朝我"时要用到。
        self.mount_pitch_robot = math.radians(float(cfg.robot.armor_tilt))
        self.mount_pitch_outpost = math.radians(float(cfg.outpost.armor_tilt))

    def _mount_pitch(self, entity_type) -> float:
        """按目标类型取安装俯仰。前哨站的板是下倾的，和车不一样。"""
        if entity_type is EntityType.Outpost:
            return self.mount_pitch_outpost
        return self.mount_pitch_robot

    def solve(self, frame, self_state) -> Observation:
        obs_armors = []

        # ---- 准备两个只跟"自车"有关的量，循环外算好 ----
        gimbal_pos = np.asarray(self_state.gimbal.pos, float).reshape(3)

        # 相机相对云台的平移（C' 的原点在相机，G 的原点在云台）。
        # 这个量每帧都一样，但每块板都要用，所以在循环外算一次。
        camera_pos_gimbal = (np.asarray(self_state.camera.pos, float).reshape(3)
                             - gimbal_pos)

        # 相机在世界系里的姿态。它同时就是 R^{C'}_{C1}：
        # 把"相机系下看到的方向"旋转成"绝对系下的方向"。
        # 注意这不是"相机到云台"的旋转——云台系的方向和绝对系相同，所以不需要再叠一层。
        R_camera_to_abs = rpy_to_R(self_state.camera.rpy)

        for det in frame.detections:
            # ============================================================
            # 分支一：符（圆靶）
            # ============================================================
            # 符没有"板面"这个概念：它是个绕轴转的圆盘，四角点也没有方向含义。
            # 所以不进 PnP，detection.center 给的已经是世界系靶心，换算一下直接用。
            if det.entity_type is EntityType.Rune:
                if det.center is None:
                    continue

                rel_pos = np.asarray(det.center, float).reshape(3)
                if self.frame == "G":
                    # 世界系 -> 云台系：只减云台原点，不转（两系方向一致）
                    rel_pos = rel_pos - gimbal_pos

                obs_armors.append(ArmorObservation(
                    entity_type=det.entity_type,
                    rel_pos=rel_pos,
                    # 圆盘没有朝向可言，给零向量；下游若要用"灯臂方向"得自己算
                    rel_rpy=np.zeros(3),
                    armor_size=det.armor_size,
                    image_points_2d=det.image_points_2d,
                    lit=det.lit,
                ))
                continue

            # ============================================================
            # 分支二：装甲板 —— 四角像素做单板 PnP
            # ============================================================
            # 四个参数各管一件事：
            #   camera_k              内参，像素 <-> 归一化坐标
            #   armor_size            板尺寸（小/大），决定 PnP 的物点尺度，也是深度的唯一来源
            #   image_points_2d       检测给的四个角点（顺序必须与物点一致）
            #   rot_camera_to_abs     相机相对绝对系的姿态，决定解出来的位姿落在哪个系
            #   mount_pitch           安装角先验，用来消法向二义
            pos_c, rpy_c = self.solver.estimate(
                camera_k=self_state.camera.K,
                armor_size=det.armor_size,
                image_points_2d=det.image_points_2d,
                rot_camera_to_abs_camera=R_camera_to_abs,
                mount_pitch=self._mount_pitch(det.entity_type),
            )
            # 解不出来通常是退化：板在画面里太小（短边只有几像素）或四点近似共线。
            # 这里直接跳过这一块，不要用上一帧的位置去凑——那会把误差藏进滤波器里。
            if pos_c is None:
                continue

            # ---- C' -> G：方向已经一致，所以 R 传单位阵，只做平移 ----
            pos_g, _ = abs_camera_to_gimbal(
                pos_c, np.eye(3), camera_pos_gimbal=camera_pos_gimbal)

            # ---- 需要绝对坐标时，再接一段 G -> W（同样只差平移）----
            rel_pos = pos_g
            if self.frame == "W":
                rel_pos, _ = gimbal_to_world(
                    pos_g, np.eye(3), gimbal_pos_world=gimbal_pos)

            # rel_rpy 在两个系里是同一个值：
            # 我们从头到尾只做了平移，没有改变任何方向，
            # 所以 rpy_c 已经是绝对系下的 [roll, 安装俯仰, 绝对偏航]，不用再换算。
            obs_armors.append(ArmorObservation(
                entity_type=det.entity_type,
                rel_pos=rel_pos,
                rel_rpy=np.asarray(rpy_c, float),
                armor_size=det.armor_size,
                image_points_2d=det.image_points_2d,
                lit=det.lit,
            ))

        # 时间戳必须原样透传：整个下游（关联、滤波、前推）都以它为唯一时间基准。
        return Observation(obs_armors, float(frame.timestamp))
