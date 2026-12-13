"""离屏验证键盘管理器的三条逻辑（不依赖窗口/显示）：

1. 系统自动重复（同一个键 30ms 内连发 KEYDOWN）只算一次 —— 长按 F1 不会造一串车；
2. 只有一辆车时按 1 不再"看不出来"，会明说"没有可切换的对象"；
3. 两辆车时按 1 正常轮换。

用法: python3 check_keys.py
"""
import os
import sys

sys.path.insert(0, "/home/suzirui/PlugYourRM")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame as pg

pg.init()

from sim.managers.keyboard_manager import KeyboardManager   # noqa: E402


class FakeRobots:
    def __init__(self):
        self.robots = []
        self.controlled_robot = None

    def add_robot(self, entity_type):
        obj = object()
        self.robots.append(obj)
        if self.controlled_robot is None:
            self.controlled_robot = obj

    def remove_robot(self, index):
        robot = self.robots.pop(index)
        if self.controlled_robot is robot:
            self.controlled_robot = self.robots[0] if self.robots else None

    def switch_control_robot(self):
        if not self.robots:
            return
        if self.controlled_robot is None:
            self.controlled_robot = self.robots[0]
            return
        idx = (self.robots.index(self.controlled_robot) + 1) % len(self.robots)
        self.controlled_robot = self.robots[idx]


class FakeSim:
    def __init__(self):
        self.robot_manager = FakeRobots()
        self.device_manager = type("D", (), {"add_device": lambda s, t: None,
                                             "remove_device": lambda s, t: None})()
        self.motion_manager = type("M", (), {"add_intents": lambda s, *a: None,
                                             "instant_stop": lambda s, r: None})()
        self.bullet_manager = type("B", (), {"switch_manual_trigger": lambda s: None})()
        self.render_manager = type("R", (), {"switch_curve_panel": lambda s: None,
                                             "cycle_curve_preset": lambda s: None})()
        self.reset = lambda: None


def keydown(key, mod=0):
    """造一个真的 pygame 事件对象（pygame 2.x 支持按属性构造）。"""
    return pg.event.Event(pg.KEYDOWN, key=key, mod=mod, unicode="", scancode=0)


def keyup(key):
    return pg.event.Event(pg.KEYUP, key=key, mod=0, scancode=0)


def main():
    km = KeyboardManager(FakeSim())
    km.simulator = FakeSim()
    km.__init__(km.simulator)          # 用干净的 fake 重建一次
    sim = km.simulator
    ok = True

    print("--- 1) 长按 F1（每 30ms 一个 KEYDOWN，共 10 个）---")
    for _ in range(10):
        km.handle_event(keydown(pg.K_F1))
        pg.time.delay(30)
    n = len(sim.robot_manager.robots)
    print(f"    造出 {n} 辆（期望 1 辆）")
    ok &= (n == 1)
    km.handle_event(keyup(pg.K_F1))

    print("--- 2) 只有 1 辆时按 1 ---")
    km.handle_event(keydown(pg.K_1))
    pg.time.delay(60)
    km.handle_event(keyup(pg.K_1))
    print(f"    最近动作：{km.last_action}")
    ok &= ("只有 1 辆" in km.last_action)

    print("--- 3) 再按 F2 变 2 辆，然后按 1 轮换 ---")
    km.handle_event(keydown(pg.K_F2)); pg.time.delay(60); km.handle_event(keyup(pg.K_F2))
    print(f"    现在 {len(sim.robot_manager.robots)} 辆")
    km.handle_event(keydown(pg.K_1)); pg.time.delay(60); km.handle_event(keyup(pg.K_1))
    print(f"    最近动作：{km.last_action}")
    ok &= ("第 2 / 2 辆" in km.last_action)
    km.handle_event(keydown(pg.K_1)); pg.time.delay(60); km.handle_event(keyup(pg.K_1))
    print(f"    最近动作：{km.last_action}（应轮回到第 1 辆）")
    ok &= ("第 1 / 2 辆" in km.last_action)

    print("--- 4) 长按 1（10 次 KEYDOWN / 30ms）应只切一次 ---")
    before = km.last_action
    for _ in range(10):
        km.handle_event(keydown(pg.K_1))
        pg.time.delay(30)
    km.handle_event(keyup(pg.K_1))
    print(f"    切换后：{km.last_action}")
    ok &= (km.last_action != before)

    print("\n结果:", "全部通过" if ok else "有失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
