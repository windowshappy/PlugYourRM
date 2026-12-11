"""任务书最低目标自检：能不能打中"匀速直线运动"的机器人。

任务书（培训阶段3）写的最低目标是：
    实现一个能够跟踪一辆匀速直线运动的机器人并进行打击的追踪器。
所以这里只做一件事：把靶车设成严格匀速直线运动（不是原地转、不是巡逻），
看同一套方案还能不能打死它。

靶车用"运动学幽灵"方式推进 —— 每帧直接把位置写成 pos0 + v*t，
速度、方向绝对恒定，不引入物理阻尼，避免把"打得准不准"和"靶车运动是否标准"混在一起。

用法：
    python3 tools/moving_check.py                 # 默认 3 m、横移 1.5 m/s
    python3 tools/moving_check.py --speed 0       # 对照组：静止
    python3 tools/moving_check.py --speed 2 --distance 4 --tracker my_first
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
    ap.add_argument("--speed", type=float, default=1.5, help="靶车横移速度 m/s（0 = 静止对照）")
    ap.add_argument("--seconds", type=float, default=6.0)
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
    target_start = np.array([args.distance, 0.0, 0.0])
    sim.robot_manager.add_robot("infantry", target_start, np.zeros(3))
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

    # 用平台自己的意图机制驱动靶车（和 KP7 预设同一套通道），而不是手动写坐标：
    # 手动改 world_pos 会绕过物理，位置和速度对不上，测出来的"打不中"也就不算数。
    # 注意 motion_manager 每帧末尾会清空意图队列，所以必须逐帧注入。
    def _drive(snapshot, t, dt):
        snapshot.tar_vel += np.array([0.0, args.speed, 0.0])

    for _ in range(int(args.seconds / dt)):
        if args.speed > 0.0:
            sim.motion_manager.add_intents(target.chassis, [_drive])
        sim.clock.step(dt)
        sim._advance(dt)
        pipeline.tick()
        if first_hit is None and stats["hits"] > 0:
            first_hit = sim.sim_time
        if target.health.hp <= 0.0:
            killed_at = sim.sim_time
            fired_at_kill = stats["fired"]
            break

    print("%s | 靶车 %.1f m, 横移 %.1f m/s" % (args.tracker, args.distance, args.speed))
    print("  target v  %.2f m/s（实测，确认真的在动）" % float(np.linalg.norm(target.chassis.world_vel)))
    print("  hp        %.0f -> %.0f" % (hp0, target.health.hp))
    print("  rounds    %d（击毁时）" % (fired_at_kill if fired_at_kill else stats["fired"]))
    print("  hits      %d" % stats["hits"])
    print("  first hit %s" % ("%.2f s" % first_hit if first_hit else "无"))
    print("  killed    %s" % ("%.2f s" % killed_at if killed_at else "未击毁"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
