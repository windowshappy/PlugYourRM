"""弹道面板截图：不开窗口，直接把一帧（含弹道剖面）存成 PNG。

用法：
    SDL_VIDEODRIVER=dummy python3 tools/traj_preview.py --out /tmp/traj.png

它同时是一个冒烟测试：能跑通说明 TrajPanel 在"没有 KeyboardManager、
没有 pipeline 预测"的情况下也不会炸（评测脚本就是这个环境）。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from core.bus import EventBus, install_public_bus, install_sys_bus  # noqa: E402

install_sys_bus(EventBus())
install_public_bus(EventBus())

import pygame as pg                                                  # noqa: E402

pg.display.init()
pg.display.set_mode((64, 64))


def main() -> int:
    ap = argparse.ArgumentParser(description="弹道面板截图 / 冒烟测试")
    ap.add_argument("--out", default="/tmp/traj_preview.png")
    ap.add_argument("--distance", type=float, default=6.0)
    ap.add_argument("--pitch", type=float, default=0.0,
                    help="云台俯仰（度，低头为正；0 = 枪口水平）")
    args = ap.parse_args()

    from config import cfg
    from sim.comm import SimComm
    from sim.simulator import Simulator

    sim = Simulator(comm=SimComm())
    sim.robot_manager.add_robot("infantry", np.zeros(3), np.zeros(3))
    sim.robot_manager.add_robot(
        "infantry", np.array([args.distance, 0.0, 0.0]), np.zeros(3))
    bot = sim.robot_manager.controlled_robot

    # 云台指向 +x，按 --pitch 压一点低头角（模拟"只瞄不补弹道"的情形）
    bot.gimbal.set_auto_aiming(False)
    bot.gimbal.world_rpy[1] = float(np.radians(args.pitch))

    dt = 1.0 / float(sim.sim_fps)
    # 先打三发、错开时间，好让画面里同时有"飞在半路的子弹"和地面落点
    for k in range(int(0.45 / dt)):
        sim.clock.step(dt)
        if k % 12 == 0:
            sim.bullet_manager.pull_trigger()
        sim._advance(dt)

    # 面板默认是关的（它会挡住主视图），这个工具专门预览面板，所以自己打开
    sim.render_manager.traj_panel.visible = True
    sim.render_manager.show()
    pg.display.flip()
    pg.image.save(sim.render_manager.viewport.screen, args.out)
    print(f"已保存 {args.out}  "
          f"（弹丸 {len(sim.bullet_manager.bullets)} 颗，"
          f"弹道面板 {'开' if sim.render_manager.traj_panel.visible else '关'}）")
    print(f"cfg.sim.frame={cfg.sim.frame}  gimbal pitch={bot.gimbal.world_rpy[1]:.3f} rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
