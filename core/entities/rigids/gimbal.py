# core/entities/rigids/gimbal.py
"""云台：带相机和枪口，安装在底盘上，有相对旋转。

位置由底盘推（Chassis.update_children 写 world_pos / world_vel），
本类只负责把状态继续推给相机与枪口。
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config import cfg
from core.algorithms.control import CascadedPID, PIDParams
from core.algorithms.math.angle import limit_rad
from core.algorithms.math.transform import rpy_to_R
from core.entities.rigids.camera import Camera
from core.entities.rigids.muzzle import Muzzle
from core.entities.property.rigid import Rigid


class Gimbal(Rigid):
    def __init__(self,
                 mount_pos: Optional[np.ndarray] = None,
                 mount_rpy: Optional[np.ndarray] = None,
                 pitch_offset: Optional[np.ndarray] = None,
                 camera_mount_pos: Optional[np.ndarray] = None,
                 muzzle_mount_pos: Optional[np.ndarray] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.mount_pos = (np.zeros(3) if mount_pos is None
                          else np.asarray(mount_pos, float).copy())
        self.mount_rpy = (np.zeros(3) if mount_rpy is None
                          else np.asarray(mount_rpy, float).copy())
        # 偏航轴系到俯仰轴的偏移：相机/枪口挂在俯仰轴之后
        self.pitch_offset = (np.zeros(3) if pitch_offset is None
                             else np.asarray(pitch_offset, float).copy())

        g = cfg.sim.gimbal
        self.alpha_max_yaw = float(g.alpha_max_yaw)
        self.alpha_max_pitch = float(g.alpha_max_pitch)

        self.camera = Camera(mount_pos=camera_mount_pos)
        self.muzzle = Muzzle(mount_pos=muzzle_mount_pos)

        self.auto_aiming = False
        self.auto_fire = False
        self.target_theta = 0.0
        self.target_omega = 0.0
        self.target_alpha = 0.0
        self.target_pitch = 0.0
        self.target_pitch_omega = 0.0
        self.target_pitch_alpha = 0.0

        self.yaw_pid = CascadedPID(
            PIDParams(kp=float(g.yaw_outer.kp),
                      ki=float(g.yaw_outer.ki),
                      kd=float(g.yaw_outer.kd),
                      max_output=float(g.yaw_outer.max_output)),
            PIDParams(kp=float(g.yaw_inner.kp),
                      ki=float(g.yaw_inner.ki),
                      kd=float(g.yaw_inner.kd),
                      max_output=float(g.yaw_inner.max_output)))
        self.pitch_pid = CascadedPID(
            PIDParams(kp=float(g.pitch_outer.kp),
                      ki=float(g.pitch_outer.ki),
                      kd=float(g.pitch_outer.kd),
                      max_output=float(g.pitch_outer.max_output)),
            PIDParams(kp=float(g.pitch_inner.kp),
                      ki=float(g.pitch_inner.ki),
                      kd=float(g.pitch_inner.kd),
                      max_output=float(g.pitch_inner.max_output)))

        self.update_children()

    # ---------------------------------------------------------- 接口
    def set_target(self, theta, omega, alpha, pitch, pitch_omega, pitch_alpha) -> None:
        self.target_theta = theta
        self.target_omega = omega
        self.target_alpha = alpha
        self.target_pitch = pitch
        self.target_pitch_omega = pitch_omega
        self.target_pitch_alpha = pitch_alpha

    def switch_auto_aiming(self) -> None:
        self.set_auto_aiming(not self.auto_aiming)

    def set_auto_aiming(self, on: bool) -> None:
        self.auto_aiming = bool(on)
        # 交接时把目标对齐到"当前姿态"、前馈清零。
        # 为什么必须做：仿真跟瞄（aim_at）每帧都会写 target_*（含视线角速度前馈），
        # 一旦切成算法驱动，算法还没算出解的那几帧会拿着这份旧目标/旧前馈去伺服，
        # 云台就会朝一个已经不存在的位置甩过去，靶车直接甩出视场。
        self.target_theta = float(self.world_rpy[2])
        self.target_pitch = float(self.world_rpy[1])
        self.target_omega = 0.0
        self.target_alpha = 0.0
        self.target_pitch_omega = 0.0
        self.target_pitch_alpha = 0.0

    def switch_auto_fire(self) -> None:
        self.set_auto_fire(not self.auto_fire)

    def set_auto_fire(self, on: bool) -> None:
        self.auto_fire = bool(on)

    # ---------------------------------------------------------- 子部件
    def update_children(self) -> None:
        """把云台状态传给相机和枪口（都挂在俯仰轴之后）。"""
        R = rpy_to_R(self.world_rpy)
        # pitch_offset 是理论链 G →(转ψ)→ Y1 →(平移 d)→ P0 里的 d，属于 Y1 系：
        # 只受偏航影响，俯仰不该把它转走（用全姿态 R 会让俯仰角把相机/枪口带偏
        # —— Hero 在 pitch 20 度时约 3.4 cm、45 度时约 7.1 cm）。
        R_yaw = rpy_to_R(np.array([0.0, 0.0, self.world_rpy[2]]))
        p1_world = self.world_pos + R_yaw @ self.pitch_offset

        self.camera.world_pos = p1_world + R @ self.camera.mount_pos
        self.camera.world_rpy = self.world_rpy + self.camera.mount_rpy
        self.camera.world_vel = self.world_vel + np.cross(
            self.world_omg, self.camera.world_pos - self.world_pos)
        self.camera.world_omg = self.world_omg.copy()

        self.muzzle.world_pos = p1_world + R @ self.muzzle.mount_pos
        self.muzzle.world_rpy = self.world_rpy + self.muzzle.mount_rpy
        self.muzzle.world_vel = self.world_vel + np.cross(
            self.world_omg, self.muzzle.world_pos - self.world_pos)
        self.muzzle.world_omg = self.world_omg.copy()

    # ---------------------------------------------------------- 控制
    def apply_control(self, dt: float) -> None:
        if not self.auto_aiming:
            return
        self._servo(dt)

    def aim_at(self, world_point, dt: float, world_vel=None) -> None:
        """仿真侧直接对准一个世界点：把目标角算出来，然后走和自瞄**同一套**伺服。

        为什么需要它：教学演示要"视野始终对着移动的车"。视野是挂在云台上的相机，
        云台一转相机就跟着转。这条路径不走算法（不需要检测、不需要 ShotSolution），
        所以靶车一离开视场也不会丢 —— 它是"仿真替你看着"，不是"算法把它跟住了"。
        因此只在该云台没有开自瞄时使用，避免和算法抢同一个云台。

        world_vel 给的是目标点的世界速度。给它是为了"提前量"：级联 PID 追一个
        匀速转动的目标必然有滞后（实测 3 m 半径、1.2 m/s 时约 3°），把视线的
        角速度作为前馈塞进 PID，滞后基本被吃掉。不给就退化成纯反馈。
        """
        d = np.asarray(world_point, float) - self.world_pos
        horiz = float(np.hypot(d[0], d[1]))
        yaw_t = math.atan2(d[1], d[0])
        pitch_t = -math.atan2(float(d[2]), max(horiz, 1e-6))

        omega_t = 0.0
        p_omega_t = 0.0
        if world_vel is not None:
            # 数值求导：把点按速度外推一个极小步，看两个角差多少。
            # 比手推 d(atan2)/dt 稳妥（不用处理 d 竖直为零的奇点）。
            eps = 1e-4
            d2 = d + np.asarray(world_vel, float) * eps
            h2 = float(np.hypot(d2[0], d2[1]))
            yaw_t2 = math.atan2(d2[1], d2[0])
            pitch_t2 = -math.atan2(float(d2[2]), max(h2, 1e-6))
            omega_t = limit_rad(yaw_t2 - yaw_t) / eps
            p_omega_t = (pitch_t2 - pitch_t) / eps

        self.set_target(yaw_t, omega_t, 0.0, pitch_t, p_omega_t, 0.0)
        self._servo(dt)

    def _servo(self, dt: float) -> None:
        """偏航/俯仰两个级联 PID + 角加速度限幅。自瞄和"仿真跟靶"共用这一段。"""
        err_theta = limit_rad(self.target_theta - self.world_rpy[2])
        sp_theta = self.world_rpy[2] + err_theta
        alpha_cmd = self.yaw_pid.update(
            sp_theta, self.world_rpy[2], self.world_omg[2],
            self.target_omega, self.target_alpha, dt)
        alpha_cmd = float(np.clip(alpha_cmd, -self.alpha_max_yaw, self.alpha_max_yaw))
        self.world_alp[2] = alpha_cmd
        self.world_omg[2] += alpha_cmd * dt
        self.world_rpy[2] += self.world_omg[2] * dt

        p_alpha = self.pitch_pid.update(
            self.target_pitch, self.world_rpy[1], self.world_omg[1],
            self.target_pitch_omega, self.target_pitch_alpha, dt)
        p_alpha = float(np.clip(p_alpha, -self.alpha_max_pitch, self.alpha_max_pitch))
        self.world_alp[1] = p_alpha
        self.world_omg[1] += p_alpha * dt
        self.world_rpy[1] += self.world_omg[1] * dt
        self.world_rpy[1] = float(np.clip(self.world_rpy[1], -np.pi / 2, np.pi / 2))
