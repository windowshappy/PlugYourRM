"""弹道体检：把"子弹到底怎么飞"打印成一张表，不需要开界面。

三件事：
    1. 不同距离的飞行时间 / 下坠 / 需要的抬枪角（这是自瞄要补的量）；
    2. 直瞄（枪口水平）在 3/6/8 m 会低多少厘米 —— 和 10 cm 高的装甲板比；
    3. 一致性：``ballistics.trajectory`` 和真实弹丸 ``Bullet`` 逐步积分的结果必须一致，
       否则"面板画的曲线"和"场上飞的子弹"会对不上。

用法：
    python3 tools/ballistic_check.py
    python3 tools/ballistic_check.py --speed 30 --drag 0.25
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from config import cfg                                              # noqa: E402
from core.algorithms.math.ballistics import (bullet_area,          # noqa: E402
                                             trajectory)


def pitch_for_distance(distance: float, *, speed: float, mass: float,
                       caliber: float, drag_cd: float, z0: float) -> tuple:
    """二分找"水平打到 distance 处、且高度正好落在 z0"的抬枪角。

    为什么要二分：带阻力的弹道是超越方程，没有解析解；但"角度 -> 落点高度"是单调的，
    二分 60 次就够精确（角度分辨率 ~1e-15 rad，远超需求）。

    返回 (抬枪角 rad, 飞到这个距离用的时间 s)；打不到返回 (None, None)。
    """
    params = dict(mass=mass, caliber=caliber, drag_cd=drag_cd,
                  rho=float(cfg.sim.air_density), gravity=float(cfg.sim.gravity))

    def shoot(angle: float):
        vel = np.array([speed * math.cos(angle), 0.0, speed * math.sin(angle)])
        # ground_z 设成比枪口低 2 cm：弹道只能在"枪口水平线以上"有效，
        # 免得二分时被落地截断当成"打高了"。
        return trajectory(np.array([0.0, 0.0, z0]), vel, ground_z=z0 - 0.02,
                          max_time=3.0, **params)

    lo, hi = -0.05, 1.2                    # 抬枪角范围：-3° ~ 69°
    if (shoot(hi).height_at(distance) or -1e9) < z0:
        return None, None                  # 69° 都够不到，物理上打不了这么远
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        z = shoot(mid).height_at(distance)
        if z is None or z < z0:
            lo = mid
        else:
            hi = mid
    angle = 0.5 * (lo + hi)
    traj = shoot(angle)
    t = float(np.interp(distance, traj.horiz_points, traj.times))
    return angle, t


def main() -> int:
    ap = argparse.ArgumentParser(description="弹道表 + 一致性自检")
    ap.add_argument("--speed", type=float, default=None, help="覆盖初速 m/s")
    ap.add_argument("--drag", type=float, default=None, help="覆盖 Cd")
    ap.add_argument("--z0", type=float, default=0.25, help="枪口高度 m")
    args = ap.parse_args()

    spec = cfg.bullet._17mm
    speed = float(args.speed if args.speed is not None else spec.speed)
    mass = float(spec.mass)
    caliber = float(spec.caliber)
    drag_cd = float(args.drag if args.drag is not None else spec.drag_cd)

    print(f"弹种 17mm  m={mass * 1000:.1f} g  Ø={caliber * 1000:.0f} mm  "
          f"Cd={drag_cd:.2f}  v0={speed:.1f} m/s  "
          f"ρ={cfg.sim.air_density:.2f}  g={cfg.sim.gravity:.2f}")
    print(f"迎风面积 A={bullet_area(caliber):.3e} m²")
    print()

    v = np.array([speed, 0.0, 0.0])
    full = trajectory(np.array([0.0, 0.0, args.z0]), v, mass=mass,
                      caliber=caliber, drag_cd=drag_cd,
                      rho=float(cfg.sim.air_density),
                      gravity=float(cfg.sim.gravity), ground_z=0.0, max_time=4.0)
    print(f"枪口水平、不打任何东西时的极限射程：{full.distance:.2f} m  "
          f"（飞行 {full.flight_time:.3f} s）")
    print()

    print("  距离    直瞄下坠      直瞄能到吗   需要抬枪角   该角下飞行时间")
    print("  -----   ----------    ----------   ----------   ------------")
    for d in (3.0, 4.0, 6.0, 8.0, 10.0):
        z = full.height_at(d)
        straight = "——" if z is None else f"{(args.z0 - z) * 100:6.1f} cm"
        reach = "能" if z is not None else f"不能(只飞 {full.distance:.1f} m)"
        ang, t = pitch_for_distance(d, speed=speed, mass=mass, caliber=caliber,
                                    drag_cd=drag_cd, z0=args.z0)
        if ang is None:
            print(f"  {d:5.1f} m   {straight:>10}   {reach:<10}   ——")
            continue
        print(f"  {d:5.1f} m   {straight:>10}   {reach:<10}   "
              f"{math.degrees(ang):6.2f}°      {t:6.3f} s")
    print()

    # ---- 一致性：同一套参数，静态积分 vs Bullet 逐步 update
    print("一致性自检（ballistics.trajectory vs Bullet.update）")
    from core.entities.rigids.bullet import Bullet
    dt = 1.0 / 240.0
    b = Bullet(np.array([0.0, 0.0, args.z0]), np.array([speed, 0.0, 0.0]),
               mass=mass, caliber=caliber, drag_cd=drag_cd, damage=0.0)
    ref = trajectory(np.array([0.0, 0.0, args.z0]), np.array([speed, 0.0, 0.0]),
                     mass=mass, caliber=caliber, drag_cd=drag_cd,
                     rho=float(cfg.sim.air_density),
                     gravity=float(cfg.sim.gravity), dt=dt, max_time=1.0)
    worst = 0.0
    for k in range(1, 200):
        b.update(dt)
        # 同一时刻的参考点（trajectory 的第 k 个采样正好是 k*dt）
        if k < len(ref.points):
            worst = max(worst, float(np.linalg.norm(b.world_pos - ref.points[k])))
    print(f"  200 步（{200 * dt:.2f} s）最大位置偏差：{worst * 1000:.3f} mm "
          f"-> {'一致' if worst < 1e-6 else '不一致，检查物理是否被改过'}")
    print()

    print("怎么读这张表：")
    print(f"  · 枪口平着打（直瞄），子弹只飞得到 {full.distance:.1f} m —— 再远就落地了；")
    print("    3 m 处已经低 7 cm，装甲板才 10 cm 高，所以直瞄必掉下沿。")
    print("  · 要打 6 m 以上必须抬枪，抬角随距离单调增大，这就是弹道解算要解的量；")
    print("    抬起来以后飞行时间也会变长（0.3 s 量级），所以还得把提前量算进去。")
    print("  · 游戏里按 T 打开弹道面板，画的就是这张表里的那条曲线，")
    print("    并且会把你场上正在飞的子弹按同一坐标系叠上去，可以肉眼核对。")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
