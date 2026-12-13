# core/algorithms/math/ballistics.py
"""弹道：一份物理，三处复用。

弹丸实体（``core/entities/rigids/bullet.py``）每帧要飞一步；渲染要"预演一条还没
打出去的弹道"好把曲线画出来；评测脚本要算"这个距离该抬多少度、直瞄会掉多少"。

这三处必须用**同一套模型**。一旦各写一份，屏幕上画的曲线和实际落点就会对不上，
学员看到的是"图里明明过靶，实际打飞"——比不画更糟。所以物理只写这一份纯函数：
不持有状态、不认识任何实体、只吃参数吐数字。

模型和 Bullet 内部完全一致：显式欧拉 + 重力 + 二次空气阻力。

    阻力      f = 0.5 * rho * A * Cd * v^2
    加速度    a = -g * z_hat - (f / m) * v_hat

17mm、25 m/s 下初始阻力减速度约 8 m/s²（约 0.8 g），所以它**不能忽略**：
6 m 处光重力就掉 30 cm，直瞄打 10 cm 高的装甲板必脱靶。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


def bullet_area(caliber: float) -> float:
    """迎风面积：把弹丸看成正圆截面。17mm -> 2.27e-4 m²。"""
    return math.pi * (float(caliber) / 2.0) ** 2


def acceleration(vel, *, mass: float, area: float, drag_cd: float,
                 rho: float, gravity: float) -> np.ndarray:
    """加速度 = 重力 + 二次阻力（方向与速度相反）。"""
    vel = np.asarray(vel, float)
    speed = float(np.linalg.norm(vel))
    acc = np.array([0.0, 0.0, -float(gravity)])
    if speed > 1e-9:
        drag = 0.5 * float(rho) * float(area) * float(drag_cd) * speed * speed
        acc = acc - (drag / float(mass)) * (vel / speed)
    return acc


def step(pos, vel, dt: float, *, mass: float, area: float, drag_cd: float,
         rho: float, gravity: float):
    """显式欧拉一步（与 Bullet.update 逐行等价）。

    别在这里偷偷换成 RK4：预演曲线和实际弹丸用的必须是同一个离散格式，
    否则画出来的会系统性偏一点，学员调参时会被这点偏差带偏。
    """
    params = dict(mass=mass, area=area, drag_cd=drag_cd, rho=rho, gravity=gravity)
    new_vel = np.asarray(vel, float) + acceleration(vel, **params) * dt
    new_pos = np.asarray(pos, float) + new_vel * dt
    return new_pos, new_vel


@dataclass
class Trajectory:
    """一条弹道的采样结果。坐标全是世界系，第一个点是枪口。"""

    points: np.ndarray                    # (n, 3)
    times: np.ndarray                     # (n,)
    impact_index: Optional[int] = None    # 打中地面(或命中)的采样下标

    @property
    def impact_point(self) -> Optional[np.ndarray]:
        return None if self.impact_index is None else self.points[self.impact_index]

    @property
    def flight_time(self) -> float:
        idx = -1 if self.impact_index is None else self.impact_index
        return float(self.times[idx])

    @property
    def horiz_points(self) -> np.ndarray:
        """每个采样点相对起点的水平距离 (n,)。俯视图/剖面图的横轴就用它。"""
        delta = self.points[:, :2] - self.points[0, :2]
        return np.linalg.norm(delta, axis=1)

    @property
    def distance(self) -> float:
        """落点的水平距离。不落地（打飞了）时给最后一个采样点。"""
        idx = -1 if self.impact_index is None else self.impact_index
        return float(self.horiz_points[idx])

    def height_at(self, distance: float) -> Optional[float]:
        """水平距离 = distance 处的高度（相对地面，绝对 z）。线性插值。"""
        h = self.horiz_points
        z = self.points[:, 2]
        if distance <= h[0]:
            return float(z[0])
        if distance > h[-1]:
            return None
        return float(np.interp(distance, h, z))


def trajectory(pos0, vel0, *, mass: float, caliber: float, drag_cd: float,
               rho: float = 1.2, gravity: float = 9.8,
               dt: float = 0.002, max_time: float = 3.0,
               ground_z: float = 0.0) -> Trajectory:
    """从枪口往前推一条弹道，直到落地或超时。

    dt 默认 2 ms：比仿真主循环（~5 ms）细一档，画出来的曲线足够光滑，
    而 3 s 上限最多 1500 个点，一帧算一次完全不心疼。
    """
    area = bullet_area(caliber)
    params = dict(mass=mass, area=area, drag_cd=drag_cd, rho=rho, gravity=gravity)

    pos = np.asarray(pos0, float).copy()
    vel = np.asarray(vel0, float).copy()

    pts = [pos.copy()]
    ts = [0.0]
    impact = None
    if pos[2] <= ground_z:
        impact = 0            # 枪口就在地上，别死循环
    t = 0.0
    while impact is None and t < max_time:
        pos, vel = step(pos, vel, dt, **params)
        t += dt
        pts.append(pos.copy())
        ts.append(t)
        if pos[2] <= ground_z:
            impact = len(pts) - 1

    return Trajectory(points=np.array(pts), times=np.array(ts), impact_index=impact)
