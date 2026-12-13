# tools/hold_demo_check.py
"""无窗口验证「定点演示」（P 键）：射手不动 + 你用方向键开靶车 + 相机始终对着靶车。

为什么单独写一个脚本：这三件事都是"看画面才知道对不对"的效果，
真开窗口逐帧看太慢、也不能自动判好坏。这里把同样的仿真跑在无窗口下，
用一个"假键盘"（直接往 pressed_keys 里塞键 + 每帧 apply_intents）开靶车，
每帧算三个可量化的指标：

    1) 射手底盘位移/转角      —— 必须逐位不变（钉死=物理步进跳过它，不是"速度很小"）
    2) 靶车走没走             —— 按 ↑←↓→ 应该真的动起来，大体走成一个方框
    3) 相机指向与靶车方位的夹角 —— "视野始终对着移动的车"的量化形式

用法：
    python3 tools/hold_demo_check.py
    python3 tools/hold_demo_check.py --seconds 8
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
    ap.add_argument("--seconds", type=float, default=6.0,
                    help="总时长；内部按四段方向键平分")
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
    target = sim.robot_manager.hand_driven
    print("按 P 后：车数 %d，预设 %s，射手被钉 %s，手控靶车 %s"
          % (len(sim.robot_manager.robots), sim.motion_manager._preset,
             sim.motion_manager.is_held(shooter.chassis),
             "有" if target is not None else "无"))
    if target is None or len(sim.robot_manager.robots) < 2:
        print("!! 没自动补靶车 / 没交出方向盘")
        return 1

    dt = 1.0 / float(sim.sim_fps)
    n = int(args.seconds / dt)
    # 四段方向键：↑ → ← → ↓ → →，每段四分之一时长，走成一个方框
    keys = [pg.K_UP, pg.K_LEFT, pg.K_DOWN, pg.K_RIGHT]
    seg = max(1, n // len(keys))

    dist, err = [], []
    path = 0.0
    prev = target.chassis.world_pos[:2].copy()

    for i in range(n):
        # 假键盘：每帧只按住"当前这一段"的键
        km.pressed_keys.clear()
        km.pressed_keys.add(keys[min(i // seg, len(keys) - 1)])
        km.apply_intents()

        sim.clock.step(dt)
        sim._advance(dt)

        tp = target.chassis.world_pos
        dist.append(float(np.linalg.norm(tp[:2] - shooter.chassis.world_pos[:2])))
        path += float(np.linalg.norm(tp[:2] - prev))
        prev = tp[:2].copy()

        cam = shooter.get_camera()
        want = np.arctan2(tp[1] - cam.world_pos[1], tp[0] - cam.world_pos[0])
        err.append(abs(wrap_deg(float(cam.world_rpy[2]) - float(want))))

    moved = float(np.linalg.norm(shooter.chassis.world_pos - shooter_pos0))
    turned = abs(wrap_deg(float(shooter.chassis.world_rpy[2]) - shooter_yaw0))
    dist, err = np.array(dist), np.array(err)
    steady = err[int(len(err) * 0.2):]

    print("\n--- 结果（%.1f s） ---" % args.seconds)
    print("  射手位移        %.3e m    （要 < 1e-9）" % moved)
    print("  射手转角        %.3e deg  （要 < 1e-9）" % turned)
    print("  靶车走过路程    %.2f m" % path)
    print("  靶车距离        %.2f ~ %.2f m" % (dist.min(), dist.max()))
    print("  相机角误差      最大 %.2f° / 稳态 %.2f°" % (err.max(), steady.max()))

    ok = (moved < 1e-9 and turned < 1e-9 and path > 1.0
          and steady.max() < 5.0)
    print("\n  %s" % ("通过：车不动、方向键开的是靶车、视野跟着走" if ok else "未通过"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
