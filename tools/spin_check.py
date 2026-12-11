"""任务书里程碑 M3 自检：能不能打中"原地小陀螺"的机器人。

任务书（培训阶段3）里 M3 是"小陀螺 + 前哨"，比 M2（匀速直线）高一级：
目标是**原地自转**，装甲板在以 0.20~0.25 m 为半径的圆上跑，切向速度 ωr。
匀速模型对这种运动是结构性错误（圆弧拟成直线），必须换"绕中心转"的模型。

用法：
    python3 tools/spin_check.py                        # 默认 3 m、2 rad/s（≈KP7 spin_slow）
    python3 tools/spin_check.py --omega 0             # 对照组：静止
    python3 tools/spin_check.py --omega 8 --distance 6  # spin_fast + 远距离
    python3 tools/spin_check.py --tracker my_first     # 看"不前推"的基线被打成什么样

与 moving_check 的区别只有一处：靶车不是给平移速度，而是给**角速度意图**
（tar_omg），走的是平台自己的旋转物理（二阶响应 + 摩擦），和 KP7 预设同一条通道。
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # 必须在 import pygame 之前

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", default="yours")
    ap.add_argument("--pose", dest="pose_solver", default="yours")
    ap.add_argument("--distance", type=float, default=3.0)
    ap.add_argument("--omega", type=float, default=2.0,
                    help="靶车自转角速度 rad/s（0 = 静止对照，8 ≈ KP7 spin_fast）")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--frame", default=None, help="覆盖 cfg.sim.frame：G 或 W")
    args = ap.parse_args()

    if args.frame:
        from config import cfg
        cfg.sim.frame = args.frame

    from sim.comm import SimComm
    from custom.comm import CustomComm

    sim_comm = SimComm()
    custom_comm = CustomComm()

    import custom
    pipeline = custom.boot(comm=custom_comm,
                           tracker_name=args.tracker,
                           pose_solver_name=args.pose_solver)

    from sim.simulator import Simulator

    sim = Simulator(comm=sim_comm)
    sim.robot_manager.add_robot("infantry", np.zeros(3), np.zeros(3))
    sim.robot_manager.add_robot("infantry", np.array([args.distance, 0.0, 0.0]), np.zeros(3))
    bot = sim.robot_manager.controlled_robot
    target = sim.robot_manager.robots[1]

    bot.gimbal.set_auto_aiming(True)
    bot.gimbal.set_auto_fire(True)

    stats = {"fired": 0, "hits": 0}
    orig_fire = sim.bullet_manager.fire_bullet
    orig_hit = sim.bullet_manager._resolve_hit

    def counting_fire(*a, **k):
        stats["fired"] += 1
        return orig_fire(*a, **k)

    def counting_hit(bullet, prev_pos, t):
        was = bool(getattr(bullet, "hit", False))
        result = orig_hit(bullet, prev_pos, t)
        if not was and bool(getattr(bullet, "hit", False)):
            stats["hits"] += 1
        return result

    sim.bullet_manager.fire_bullet = counting_fire
    sim.bullet_manager._resolve_hit = counting_hit

    dt = 1.0 / float(sim.sim_fps)
    hp0 = target.health.hp
    first_hit = killed_at = fired_at_kill = None
    yaw_prev = float(target.chassis.world_rpy[2])
    yaw_total = 0.0

    # 和 moving_check 一样走平台自己的意图通道（KP7 预设用的也是这条），
    # 每帧必须重新注入：MotionManager.update() 末尾会清空意图队列。
    def _spin(snapshot, t, dt):
        snapshot.tar_omg += np.array([0.0, 0.0, args.omega])

    for _ in range(int(args.seconds / dt)):
        if args.omega != 0.0:
            sim.motion_manager.add_intents(target.chassis, [_spin])
        sim.clock.step(dt)
        sim._advance(dt)
        pipeline.tick()
        # 实测转过的角度：确认靶车真的在转（也用来核对 ω 是否被物理打折）
        yaw_now = float(target.chassis.world_rpy[2])
        yaw_total += (yaw_now - yaw_prev)
        yaw_prev = yaw_now
        if first_hit is None and stats["hits"] > 0:
            first_hit = sim.sim_time
        if target.health.hp <= 0.0:
            killed_at = sim.sim_time
            fired_at_kill = stats["fired"]
            break

    print("%s | 靶车 %.1f m, 自转 %.1f rad/s" % (args.tracker, args.distance, args.omega))
    print("  target w  %.2f rad/s（实测，确认真的在转）"
          % (yaw_total / max(sim.sim_time, 1e-6)))
    print("  hp        %.0f -> %.0f" % (hp0, target.health.hp))
    print("  rounds    %d（击毁时）" % (fired_at_kill if fired_at_kill else stats["fired"]))
    print("  hits      %d" % stats["hits"])
    print("  first hit %s" % ("%.2f s" % first_hit if first_hit else "无"))
    print("  killed    %s" % ("%.2f s" % killed_at if killed_at else "未击毁"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
