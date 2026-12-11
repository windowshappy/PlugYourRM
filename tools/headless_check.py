# tools/headless_check.py
"""无窗口联调：把一局仿真跑成一次可复现的测试。

不开 pygame 窗口，直接把 真值 -> 检测 -> PnP -> 跟踪 -> 弹道 -> 云台 -> 命中
跑成一条链路，输出"打了几发、中了几发、首中多久、多久击毁"。

用法：
    python3 tools/headless_check.py --distance 3
    python3 tools/headless_check.py --tracker my_first --distance 6
    python3 tools/headless_check.py --distance 3 --frame W

它是评测脚本的种子：把这里的"一辆静止步兵"换成固定场景表
（静止 / 小陀螺 / 大陀螺 / 巡逻 / 前哨 / 符），就是 docs 里说的 bench。
"""
from __future__ import annotations

import argparse
import os
import sys

# 必须在 import pygame 之前设置：SDL 用 dummy 驱动就不会尝试开窗口/初始化音频，
# 于是没有显示器、没有声卡（服务器、WSL、CI）也能跑完整一局。
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# 让 `python3 tools/headless_check.py` 也能 import 到项目根下的包
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np

from core.bus import EventBus, install_public_bus, install_sys_bus

# 总线是全局单例，必须先装好再 import 任何会发消息的模块（Simulator / pipeline），
# 否则那些模块在 import 期就拿不到 bus。
install_sys_bus(EventBus())
install_public_bus(EventBus())

import pygame as pg

# 即使不显示，也要有一个 display surface：渲染/字体/图像路径都假设它存在
pg.display.init()
pg.display.set_mode((64, 64))


def main() -> int:
    ap = argparse.ArgumentParser(description="无窗口联调")
    ap.add_argument("--tracker", default="yours")
    ap.add_argument("--pose", default="yours", dest="pose_solver")
    ap.add_argument("--distance", type=float, default=3.0, help="目标距离（米）")
    ap.add_argument("--angle", type=float, default=0.0,
                    help="目标方位角（度，0 = 正前方 +x）")
    ap.add_argument("--seconds", type=float, default=3.0, help="最长仿真时长")
    ap.add_argument("--frame", default=None, choices=("G", "W"),
                    help="覆盖 cfg.sim.frame（默认用配置）")
    args = ap.parse_args()

    # 覆盖坐标系出口：W 系下 rel_pos 是绝对坐标，G 系下相对云台。
    # 用它可以在同一套方案上验证两条换算分支是否都正确。
    if args.frame:
        from config import cfg
        cfg.sim.frame = args.frame

    from sim.comm import SimComm
    from custom.comm import CustomComm

    # 两个通信模块各管一个方向：sim 发检测、custom 发指令。它们只通过总线耦合。
    sim_comm = SimComm()
    custom_comm = CustomComm()

    import custom
    # 和 GUI 里选完实现后做的事完全一样：注册表查名字 -> 建实例 -> 装到 pipeline
    pipeline = custom.boot(comm=custom_comm,
                           tracker_name=args.tracker,
                           pose_solver_name=args.pose_solver)

    from sim.simulator import Simulator

    # 一辆自车在原点；一辆靶车按 (距离, 方位角) 摆放，车头都朝 +x
    sim = Simulator(comm=sim_comm)
    sim.robot_manager.add_robot("infantry", np.zeros(3), np.zeros(3))
    rad = np.radians(args.angle)
    target_pos = np.array([args.distance * np.cos(rad),
                           args.distance * np.sin(rad), 0.0])
    sim.robot_manager.add_robot("infantry", target_pos, np.zeros(3))
    bot = sim.robot_manager.controlled_robot
    target = sim.robot_manager.robots[1]

    # 相当于开局按 KP9 + KP8：云台交给方案驱动、允许自动开火
    bot.gimbal.set_auto_aiming(True)
    bot.gimbal.set_auto_fire(True)

    # BulletManager 自己不带统计，这里用"包一层"的方式计数，
    # 比改产品代码更安全（不动 sim/ 的任何逻辑）。
    stats = {"fired": 0, "hits": 0}
    orig_fire = sim.bullet_manager.fire_bullet
    orig_hit = sim.bullet_manager._resolve_hit

    def counting_fire(*a, **k):
        stats["fired"] += 1
        return orig_fire(*a, **k)

    def counting_hit(bullet, prev_pos, t):
        # 只在"从没命中变成命中"的那一刻计数：一发子弹可能被多帧检测到
        was = bool(getattr(bullet, "hit", False))
        result = orig_hit(bullet, prev_pos, t)
        if not was and bool(getattr(bullet, "hit", False)):
            stats["hits"] += 1
        return result

    sim.bullet_manager.fire_bullet = counting_fire
    sim.bullet_manager._resolve_hit = counting_hit

    # 步长取自仿真配置（而不是 1/200 写死），改 sim_fps 时这里自动跟着变
    dt = 1.0 / float(sim.sim_fps)
    hp0 = target.health.hp
    first_hit = killed_at = fired_at_kill = None

    for _ in range(int(args.seconds / dt)):
        # 顺序有讲究：先推进时钟（给检测打时间戳），再走物理，最后跑方案。
        # 反过来会让方案读到"未来"的状态。
        sim.clock.step(dt)
        sim._advance(dt)
        pipeline.tick()
        if first_hit is None and stats["hits"] > 0:
            first_hit = sim.sim_time
        # 击毁即停：不然剩下的时间会继续打空气，污染"发弹数"这个指标
        if target.health.hp <= 0.0:
            killed_at = sim.sim_time
            fired_at_kill = stats["fired"]
            break

    # 输出按"能判断好坏"排序：先看能不能打死、几发打死，再看快不快
    print("%s @ %.1f m / %.0f deg  frame=%s" % (args.tracker, args.distance,
                                                 args.angle, args.frame or "cfg"))
    print("  hp        %5.0f -> %.0f" % (hp0, target.health.hp))
    print("  rounds    %s（击毁时）" %
          (fired_at_kill if fired_at_kill is not None else ">%d" % stats["fired"]))
    print("  hits      %d" % stats["hits"])
    print("  first hit %s" % ("%.2f s" % first_hit if first_hit else "--"))
    print("  killed    %s" % ("%.2f s" % killed_at if killed_at else "--"))

    custom.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
