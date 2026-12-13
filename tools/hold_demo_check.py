# tools/hold_demo_check.py
"""无窗口验证「定点演示」（P 键）：射手不动 + 靶车绕圈 + 相机始终对着靶车。

为什么单独写一个脚本：这三个条件都是"看画面才知道对不对"的效果，
但真开窗口逐帧看太慢、也不能自动判好坏。这里把同样的仿真跑在无窗口下，
每帧算三个可量化的指标，跑完直接给结论：

    1) 射手底盘位移/转角      —— 必须逐位不变（钉死的意思是"物理步进跳过它"，不是"速度很小"）
    2) 靶车到射手的距离       —— orbit 预设把半径锁死，距离应近似恒定
    3) 相机指向与靶车方位的夹角 —— "视野始终对着移动的车"的量化形式

用法：
    python3 tools/hold_demo_check.py
    python3 tools/hold_demo_check.py --seconds 8 --auto-aim
"""
from __future__ import annotations

import argparse
import os
import sys

# 无窗口：必须在 import pygame 之前设好驱动
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np

from core.bus import EventBus, install_public_bus, install_sys_bus

install_sys_bus(EventBus())
install_public_bus(EventBus())

import pygame as pg

pg.display.init()
pg.display.set_mode((64, 64))


def wrap_deg(a):
    """把弧度差归一化到 (-180, 180] 度，避免 359° 与 1° 被算成 358°。"""
    return (np.degrees(a) + 180.0) % 360.0 - 180.0


def main() -> int:
    ap = argparse.ArgumentParser(description="定点演示验证")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--auto-aim", action="store_true",
                    help="同时打开 KP9 自瞄：验证两条路径互斥（算法接管，仿真不抢）")
    args = ap.parse_args()

    from sim.comm import SimComm
    from sim.simulator import Simulator
    from sim.managers.keyboard_manager import KeyboardManager

    sim = Simulator(comm=SimComm())
    # 开局只有一辆车：定点演示应当自己补一辆靶车（用户不必先按 F2）
    sim.robot_manager.add_robot("infantry", np.zeros(3), np.zeros(3))
    km = KeyboardManager(sim)

    shooter = sim.robot_manager.controlled_robot
    shooter_pos0 = shooter.chassis.world_pos.copy()
    shooter_yaw0 = float(shooter.chassis.world_rpy[2])

    # 等价于按一下 P
    km._toggle_hold_demo()
    print("按 P 后：车数 %d，预设 %s，射手被钉 %s"
          % (len(sim.robot_manager.robots), sim.motion_manager._preset,
             sim.motion_manager.is_held(shooter.chassis)))
    if len(sim.robot_manager.robots) < 2:
        print("!! 没自动补靶车")
        return 1

    target = next(r for r in sim.robot_manager.robots if r is not shooter)
    print("靶车初始位置 %s（%.2f m）"
          % (np.round(target.chassis.world_pos[:2], 2),
             np.linalg.norm(target.chassis.world_pos[:2])))

    if args.auto_aim:
        shooter.gimbal.set_auto_aiming(True)

    dt = 1.0 / float(sim.sim_fps)
    n = int(args.seconds / dt)

    dist = []
    err = []
    tgt_path = 0.0
    prev_pos = target.chassis.world_pos[:2].copy()

    for _ in range(n):
        sim.clock.step(dt)
        sim._advance(dt)   # 只走仿真：不跑 pipeline，避免自瞄干扰这条观测

        tp = target.chassis.world_pos
        dist.append(float(np.linalg.norm(tp[:2] - shooter.chassis.world_pos[:2])))
        tgt_path += float(np.linalg.norm(tp[:2] - prev_pos))
        prev_pos = tp[:2].copy()

        # 相机指向：相机 world_rpy[2] 是偏航；相机位置在云台上，几乎就是云台位置
        cam = shooter.get_camera()
        want = np.arctan2(tp[1] - cam.world_pos[1], tp[0] - cam.world_pos[0])
        err.append(abs(wrap_deg(float(cam.world_rpy[2]) - float(want))))

    shooter_pos1 = shooter.chassis.world_pos.copy()
    shooter_yaw1 = float(shooter.chassis.world_rpy[2])
    moved = float(np.linalg.norm(shooter_pos1 - shooter_pos0))
    turned = abs(wrap_deg(shooter_yaw1 - shooter_yaw0))

    dist = np.array(dist)
    err = np.array(err)
    # 头 0.5 s 是伺服从初始姿态追过去的过渡段，稳态误差只看后半段
    steady = err[int(len(err) * 0.4):]

    print("\n--- 结果（%.1f s） ---" % args.seconds)
    print("  射手位移        %.3e m    （要 < 1e-9）" % moved)
    print("  射手转角        %.3e deg  （要 < 1e-9）" % turned)
    print("  靶车走过路程    %.2f m" % tgt_path)
    print("  靶车距离        %.2f ~ %.2f m（极差 %.3f）"
          % (dist.min(), dist.max(), dist.max() - dist.min()))
    print("  相机角误差      最大 %.2f° / 稳态 %.2f°" % (err.max(), steady.max()))

    ok = (moved < 1e-9 and turned < 1e-9 and tgt_path > 1.0
          and steady.max() < 3.0)
    print("\n  %s" % ("通过：车不动、靶在绕圈、视野跟着走" if ok else "未通过"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
