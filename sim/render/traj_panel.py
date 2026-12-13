# sim/render/traj_panel.py
"""弹道剖面面板：把"子弹是怎么掉下去的"画给学员看。

为什么需要它：主视图是**俯视**图，弹道在这种视角下永远是一条直线——下坠完全看不见。
学员于是很容易得出错误结论："我明明瞄准了，为什么打不中？"
这个面板换成"距离 - 高度"的侧视图，同一颗子弹就变成了标准的抛物线：

    横轴 = 水平距离（米）      纵轴 = 高度（米，0 是地面）

面板里画三样东西：
    1. 弹道曲线   —— 从枪口沿当前云台指向，用**和真实弹丸同一套物理**预演出来；
    2. 直瞄参考线 —— 从枪口水平拉过去的一条虚线。曲线和它的高度差就是"下坠"；
    3. 真实弹丸   —— 场上正在飞的子弹，按 (水平距离, 高度) 折到同一张图上，
                     所以能看到"预测的曲线"和"实际飞的子弹"严丝合缝地重合。

`T` 键开关。数据来自 ``core/algorithms/math/ballistics.py``，不在这里重算物理。
"""
from __future__ import annotations

import numpy as np
import pygame as pg

from config import cfg
from core.algorithms.math.ballistics import trajectory
from core.algorithms.math.transform import rpy_to_R

# 面板配色：比主视图更暗，避免抢视线
_BG = (14, 16, 20, 248)
_BORDER = (70, 78, 92)
_GRID = (40, 46, 56)
_AXIS = (96, 104, 118)
_TEXT = (214, 220, 230)
_DIM = (132, 140, 154)
_CURVE = (80, 220, 255)      # 预测弹道
_AIM = (150, 156, 168)       # 直瞄参考线
_IMPACT = (255, 96, 96)      # 落点

#: 面板贴在主视图右上角（主视图 1000x840，这块区域平时是空的）
_PANEL_RECT = (556, 16, 430, 300)


class TrajPanel:
    def __init__(self, viewport, resources):
        self.viewport = viewport
        self.resources = resources
        self.rect = pg.Rect(*_PANEL_RECT)
        # 默认关：这块浮在主视图右上角，会挡住靶车和视场扇形。
        # 弹道要看的时候按 T 叫出来，看完再按 T 收掉。
        self.visible = False

    # ---------------------------------------------------------------- 开关
    def switch_visible(self) -> bool:
        self.visible = not self.visible
        return self.visible

    def reset(self) -> None:
        """无状态面板，复位时什么都不用做（留着接口和别的视图对齐）。"""
        return

    # ---------------------------------------------------------------- 主入口
    def draw(self, controlled, bullets, robots=None) -> None:
        vp = self.viewport
        rect = self.rect

        # 面板画在主视图之上，统一开裁剪：文字/曲线溢出时会在这里被切掉，
        # 不会糊到右边的相机视图上。
        vp.set_clip(rect)

        # 半透明底：直接铺一块带 alpha 的面，叠在主视图上
        layer = pg.Surface(rect.size, pg.SRCALPHA)
        layer.fill(_BG)
        vp.screen.blit(layer, rect.topleft)
        pg.draw.rect(vp.screen, _BORDER, rect, 1)

        small = self.resources.info_font(14)
        tiny = self.resources.info_font(13)

        spec = cfg.bullet._17mm
        speed = float(spec.speed)
        vp.screen.blit(
            small.render(f"弹道 BALLISTIC   17mm  v0={speed:.1f} m/s", True, _TEXT),
            (rect.left + 12, rect.top + 8))

        if controlled is None:
            vp.screen.blit(tiny.render("没有受控车：按 F1/F2 造一辆再看弹道", True, _DIM),
                           (rect.left + 12, rect.top + 40))
            vp.clear_clip()
            return

        # ---- 预演：枪口位置 + 当前云台指向（出膛速度还要叠加枪口自身的世界速度）
        muzzle = controlled.get_muzzle()
        pos0 = np.asarray(muzzle.world_pos, float)
        direction = rpy_to_R(controlled.gimbal.world_rpy) @ np.array([1.0, 0.0, 0.0])
        vel0 = np.asarray(muzzle.world_vel, float) + speed * direction

        traj = trajectory(pos0, vel0,
                          mass=float(spec.mass), caliber=float(spec.caliber),
                          drag_cd=float(spec.drag_cd),
                          rho=float(cfg.sim.air_density),
                          gravity=float(cfg.sim.gravity),
                          # 这里是"每帧算一次"的预演，精度够画线就行：
                          # 4 ms 步长下平射约 60 个点、耗时 0.6 ms；
                          # 而真实弹丸仍由 Bullet 以仿真步长积分，不受影响。
                          dt=0.004, max_time=1.0)
        self._draw_plot(rect, traj, pos0, bullets, tiny, small, controlled,
                        list(robots or []))
        vp.clear_clip()

    # ---------------------------------------------------------------- 绘图
    def _draw_plot(self, rect, traj, pos0, bullets, tiny, small, controlled, robots) -> None:
        vp = self.viewport
        # 绘图区：上边留 66 px 写标题+结论，左边留 40 px 写高度刻度，下边留 26 px 写距离刻度
        x0, x1 = rect.left + 40, rect.right - 14
        y0, y1 = rect.bottom - 26, rect.top + 66

        # 横轴上限：跟着落点走，但限制在 3~12 m（太短看不出弧度，太长全是空白）
        span = float(np.clip(traj.distance * 1.05, 3.0, 12.0))
        # 纵轴上限：枪口高度 + 一点余量，最低 0.6 m
        z_top = max(0.6, float(pos0[2]) + 0.25)

        def sx(distance):                       # 距离 -> 屏幕 x
            return int(x0 + (x1 - x0) * (distance / span))

        def sy(z):                              # 高度 -> 屏幕 y
            return int(y0 - (y0 - y1) * (z / z_top))

        pg.draw.line(vp.screen, _AXIS, (x0, y0), (x1, y0), 1)     # 地面（z=0）
        pg.draw.line(vp.screen, _AXIS, (x0, y1), (x0, y0), 1)     # 高度轴

        # 网格 + 刻度：距离每 2 m 一条，高度每 0.1 m 一条
        step_m = 2.0
        d = step_m
        while d < span:
            pg.draw.line(vp.screen, _GRID, (sx(d), y1), (sx(d), y0), 1)
            vp.screen.blit(tiny.render(f"{d:.0f}", True, _DIM), (sx(d) - 4, y0 + 4))
            d += step_m
        z = 0.1
        while z < z_top:
            pg.draw.line(vp.screen, _GRID, (x0, sy(z)), (x1, sy(z)), 1)
            vp.screen.blit(tiny.render(f"{z:.1f}", True, _DIM), (x0 - 34, sy(z) - 7))
            z += 0.1

        # ---- 直瞄参考线：枪口高度水平拉出去（"不补弹道"时子弹本该走的路）。
        # 用虚线段画，免得和弹道曲线混淆；曲线与它之间的高度差就是"下坠"。
        y_aim = sy(pos0[2])
        x = x0
        while x < x1:
            pg.draw.line(vp.screen, _AIM, (x, y_aim), (min(x + 6, x1), y_aim), 1)
            x += 12

        # ---- 弹道曲线
        horiz = traj.horiz_points
        pts = [(sx(float(h)), sy(float(z))) for h, z in zip(horiz, traj.points[:, 2])
               if h <= span]
        if len(pts) >= 2:
            pg.draw.lines(vp.screen, _CURVE, False, pts, 2)

        # ---- 真实弹丸：按 (水平距离, 高度) 折到同一张图上
        for bullet in bullets:
            if bullet.hit or not bullet.active:
                continue
            delta = np.asarray(bullet.world_pos, float) - np.asarray(bullet.origin, float)
            dist = float(np.linalg.norm(delta[:2]))
            if dist > span:
                continue
            pg.draw.circle(vp.screen, self.resources.c.bullet,
                           (sx(dist), sy(float(bullet.world_pos[2]))), 3)

        # ---- 枪口 & 落点
        pg.draw.rect(vp.screen, _TEXT, pg.Rect(x0 - 3, sy(pos0[2]) - 3, 6, 6), 1)
        drop = self._drop_at(traj, traj.distance, pos0[2])
        impact = traj.impact_point
        if impact is not None:
            cx = sx(float(np.linalg.norm((impact - pos0)[:2])))
            cy = sy(0.0)
            pg.draw.line(vp.screen, _IMPACT, (cx - 6, cy - 6), (cx + 6, cy + 6), 2)
            pg.draw.line(vp.screen, _IMPACT, (cx + 6, cy - 6), (cx - 6, cy + 6), 2)

        # ---- 文字：结论放标题下面（一行读数，省得学员自己量）
        info = (f"落点 {traj.distance:.2f} m   飞行 {traj.flight_time:.3f} s   "
                f"下坠 {drop * 100:.0f} cm")
        vp.screen.blit(small.render(info, True, _CURVE), (rect.left + 12, rect.top + 28))

        # 目标距离处的下坠量（这才是"为什么打不中"的直接答案）
        note = self._target_note(controlled, robots, traj)
        if note:
            vp.screen.blit(tiny.render(note, True, _DIM), (rect.left + 12, rect.top + 48))

    # ---------------------------------------------------------------- 数值
    @staticmethod
    def _drop_at(traj, distance: float, z0: float) -> float:
        """水平 distance 处，弹道比"枪口水平线"低了多少米。"""
        z = traj.height_at(distance)
        return 0.0 if z is None else max(0.0, float(z0) - float(z))

    def _target_note(self, controlled, robots, traj) -> str:
        """如果场上有受控车以外的车，就在它所在距离处报一次下坠量。

        这是整个面板最有教学价值的一句：6 m 处下坠 30 cm，而装甲板只有 10 cm 高，
        "直瞄必脱靶"就不再是一句口号，而是一个能读出来的数。
        """
        others = [r for r in robots if r is not controlled]
        if not others:
            return ""
        mine = np.asarray(controlled.chassis.world_pos, float)
        best = min(others, key=lambda r: float(
            np.linalg.norm(np.asarray(r.chassis.world_pos, float) - mine)))
        delta = np.asarray(best.chassis.world_pos, float) - mine
        dist = float(np.linalg.norm(delta[:2]))
        if dist < 0.2:
            return ""
        if dist > traj.distance:
            return f"靶 {dist:.1f} m：平射只到 {traj.distance:.1f} m，够不着"
        drop = self._drop_at(traj, dist, float(traj.points[0][2]))
        return f"靶 {dist:.1f} m：直瞄低 {drop * 100:.0f} cm"
