# sim/managers/keyboard_manager.py
"""键盘管理器：把 pygame 键盘事件翻译成意图与语义动作。

两类产出：
    持续状态 —— 当前按住了哪些键，`apply_intents()` 每帧合成一次运动意图
    一次性动作 —— 切换 / 创建 / 删除 / 触发，事件到达即执行

职责边界：
    不直接改实体状态（急停走 MotionManager.instant_stop）；不做开火决策；不绘制；
    不管进程退出（`QUIT` 与 `ESC` 归 Runner）。

两条既定约定：
    1. **平移参照可切换，默认车头系**：合成方向后按车头偏航旋转（↑ = 车头方向），
       按 H 切成场地系（↑ = 世界 +x，与车头无关）；再归一化到 TAR_SPEED。
       归一化归本模块 —— MotionManager 只把 tar_vel 当绝对目标速度消费。
    2. **旋转意图与平移意图同形**（都是往 6 维目标里加三维向量），yaw / pitch 各写各的轴。
       把旋转压成一个标量会把俯仰塞进进偏航通道，这个错误在形状上被杜绝。

开火开关的分工：KP9 = 自动瞄准、KP8 = 自动开火（都在 gimbal，作用于受控车）、
KP0 = 手动连发（在 BulletManager，不受 auto_fire 约束，用于不开自瞄试弹道）。

**键位设计的一条硬规矩：造车/删车不许用"前缀键 + 数字"这种组合键。**
原来 `Enter + 1` 造英雄、`1` 单独按是切换受控车——同一个物理键上有两种语义，
只能靠"Enter 现在还按着吗"来区分，而 Enter 的 KEYUP 会丢（丢焦点、窗口被抢、
切输入法），一旦丢了，之后每次按 1 都会造一辆英雄，表现就是"车凭空多一辆"。
现在改成：造车 F1~F6、按住 Shift 是删，`1` 只负责切换，语义互不重叠。
Shift 用事件自带的 `event.mod` 判断（SDL 在 KEYDOWN 里直接给了当时的修饰键状态），
不再自己维护"哪些键按着"，从根上不存在粘键。
"""
from __future__ import annotations

import math
from typing import Optional, Set

import numpy as np

from core.entities.property.entity_types import EntityType
from core.entities.property.motion import Motion, MotionConfig
import pygame as pg


class KeyboardManager:
    def __init__(self, simulator):
        self.simulator = simulator
        self.pressed_keys: Set[int] = set()

        #: 平移参照：body = 车头系（↑ 永远朝车头），field = 场地系（↑ = 世界 +x）。
        #: 默认车头系——刚上手按 ↑ 就该往前走；按 H 切场地系。
        self.trans_frame = "body"

        #: 最近一次改动车队的动作，渲染层会显示在 CAR 段（诊断"车会不会凭空多一辆"）
        self.last_action = ""

        #: 定点演示（P 键）：射手底盘钉死、靶车绕圈、视野始终对着靶车
        self.hold_demo = False

        # ------------------------------------------------ 键位表（数据，不是逻辑）
        # 平移：键 -> 场地轴单位向量（+x 俯视图向上、+y 向左、+z 向上）
        self.trans_keys = {
            pg.K_UP: Motion.FORWARD, pg.K_DOWN: Motion.BACKWARD,
            pg.K_LEFT: Motion.LEFT, pg.K_RIGHT: Motion.RIGHT,
            pg.K_g: Motion.UP, pg.K_b: Motion.DOWN,
        }

        def about_z(value):
            return np.array([0.0, 0.0, float(value)])

        def about_y(value):
            return np.array([0.0, float(value), 0.0])

        # 底盘旋转：绕 Z
        self.chassis_rot_keys = {
            pg.K_a: about_z(Motion.CHASSIS_CCW_SLOW),
            pg.K_d: about_z(Motion.CHASSIS_CW_SLOW),
            pg.K_z: about_z(Motion.CHASSIS_CCW_FAST),
            pg.K_c: about_z(Motion.CHASSIS_CW_FAST),
        }
        # 云台旋转：Q/E 绕 Z（偏航），W/X 绕 Y（俯仰）
        self.gimbal_rot_keys = {
            pg.K_q: about_z(Motion.GIMBAL_YAW_LEFT),
            pg.K_e: about_z(Motion.GIMBAL_YAW_RIGHT),
            pg.K_w: about_y(Motion.GIMBAL_PITCH_UP),
            pg.K_x: about_y(Motion.GIMBAL_PITCH_DOWN),
        }

        # 造车 / 造装置：F 键，独立于任何"前缀键"，不存在和单键抢语义的可能。
        # 和所有 F 键一样，笔记本上可能要配合 Fn 按（ThinkPad 默认把 F1~F12 当多媒体键）。
        self.create_keys = {
            pg.K_F1: EntityType.Hero,
            pg.K_F2: EntityType.Infantry,
            pg.K_F3: EntityType.Sentry,
            pg.K_F4: EntityType.Engineer,
            pg.K_F5: EntityType.Outpost,
            pg.K_F6: EntityType.Rune,
        }
        # 删车用"第几辆"：F1 删第 1 辆、F2 删第 2 辆……（存的是列表下标，从 0 起）。
        # 位置是按车队顺序，不是按车型 —— 同一种车可以有好几辆，只有序号唯一。
        self.remove_slot_keys = {pg.K_F1: 0, pg.K_F2: 1, pg.K_F3: 2, pg.K_F4: 3}

        self.spec_key_func_map = {
            pg.K_r: self._reset,
            pg.K_SPACE: self._instant_stop,
            pg.K_h: self._toggle_trans_frame,
            pg.K_KP9: self._toggle_auto_aiming,
            pg.K_KP8: self._toggle_auto_fire,
            pg.K_KP0: self._toggle_manual_trigger,
            pg.K_KP7: self._cycle_preset,
            pg.K_m: self._toggle_curve_panel,
            pg.K_t: self._toggle_traj_panel,
            pg.K_p: self._toggle_hold_demo,
            pg.K_KP4: self._cycle_curve_preset,
            pg.K_KP5: self._switch_rune_mode,
            pg.K_KP6: self._trigger_rune,
        }

        # ------------------------------------------------ 按住不放的自动重复
        # 为什么需要：WSLg 的窗口是 Windows 侧的一个远程窗口，按住键时
        # **Windows 自己的自动重复**会把同一个键以每秒几十次的速度转发进 X，
        # 而 SDL 的 set_repeat 管不到这一层（它只控制 SDL 自己造不造重复事件）。
        # 后果：按住 `1` 会在一瞬间连续切换几十次受控车——相机疯狂跳，看起来
        # 就像"车一直在多出来"；按住 F1 更直接，一秒钟能造出几十辆。
        #
        # 判据：同一个键上一次 KEYDOWN 到现在不到 REPEAT_GAP_MS，就认定这次是
        # 自动重复，直接丢掉。人手指连按不可能快过 400 ms，而系统重复间隔通常
        # 是 30~50 ms，两边分得很开。
        # 反过来，如果两次 KEYDOWN 的间隔超过这个值，说明中间断过（KEYUP 丢了，
        # 或者用户真的又按了一次），按"新的一次按下"处理，避免按键被永久卡死。
        self.REPEAT_GAP_MS = 400
        self._down_at = {}   # key -> 上一次收到 KEYDOWN 的时刻（毫秒）

    # ------------------------------------------------------------ 事件
    def handle_event(self, event) -> None:
        """每个 KEYDOWN / KEYUP / 窗口事件调一次。退出与 QUIT 归 Runner，这里不管。"""
        if event.type == pg.WINDOWFOCUSLOST:
            # 失焦时操作系统不发 KEYUP：残留的按键会持续注入意图（车一直走）。
            # 清空 pressed_keys，下一帧起 apply_intents 不再产生任何意图。
            self.pressed_keys.clear()
            self._down_at.clear()
            return
        if event.type == pg.KEYDOWN:
            now = pg.time.get_ticks()
            prev = self._down_at.get(event.key)
            self._down_at[event.key] = now
            # 系统自动重复：这个键还按着，间隔又短 -> 不是新的"按下"，丢掉。
            if prev is not None and (now - prev) < self.REPEAT_GAP_MS \
                    and event.key in self.pressed_keys:
                return
            self.pressed_keys.add(event.key)
            # 把事件自带的修饰键状态一起传下去：Shift 决定 F 键是"造"还是"删"。
            # 读 event.mod 而不是自己记 Shift 按没按过，就不存在修饰键粘住的问题。
            self.handle_single_key(event.key, getattr(event, "mod", 0))
        elif event.type == pg.KEYUP:
            self.pressed_keys.discard(event.key)
            self._down_at.pop(event.key, None)

    # ------------------------------------------------------------ 意图
    def apply_intents(self) -> None:
        """把当前按住的键合成成意图注入 MotionManager。每帧调一次（在 run 之前）。"""
        robot = self.simulator.robot_manager.controlled_robot
        if robot is None:
            return
        # 定点演示：方向盘交给"被打的那辆车"。
        # 受控车（射手）不接管键盘 —— 它是被钉住的观察者，相机和方案都看它。
        # 这样"按 P 之后方向键开谁"就不再含糊：开的是靶车。
        hand = self.simulator.robot_manager.hand_driven
        if self.hold_demo and hand is not None and hand is not robot:
            robot = hand
        chassis = robot.chassis
        gimbal = robot.gimbal
        mm = self.simulator.motion_manager

        # 平移：多键合成方向，归一化到 TAR_SPEED（车头系时先按车头偏航旋转）
        #
        # 为什么要归一化：同时按 ↑ 和 → 时两向量相加长度是 √2，
        # 不归一化就会斜着走更快（而且物理上限一样，表现为"斜走起步更猛"）。
        total = np.zeros(3)
        for key, vec in self.trans_keys.items():
            if key in self.pressed_keys:
                total += vec
        norm = float(np.linalg.norm(total))
        if norm > 1e-9:
            direction = total / norm
            if self.trans_frame == "body":
                # 把"相对车头的方向"绕 Z 转成"世界方向"。
                # 表里存的是车体轴（↑ = +x 车头），physics 只认世界速度，
                # 所以这里是唯一需要"车头是谁"的一步。
                # 只绕 Z：平移不做俯仰/横滚，底盘那两轴由物理约束压住。
                yaw = float(chassis.world_rpy[2])
                cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
                # 标准 Rz 旋转：(x, y) -> (x cos - y sin, x sin + y cos)
                direction = np.array([
                    cos_yaw * direction[0] - sin_yaw * direction[1],
                    sin_yaw * direction[0] + cos_yaw * direction[1],
                    direction[2],
                ])
            mm.add_intents(chassis, [self._make_intent(direction * MotionConfig.TAR_SPEED)])

        # 底盘旋转：各键叠加，不归一化（同时按慢转+快转就该更快）
        omg = np.zeros(3)
        for key, vec in self.chassis_rot_keys.items():
            if key in self.pressed_keys:
                omg += vec
        if float(np.linalg.norm(omg)) > 1e-9:
            mm.add_intents(chassis, [self._make_intent(omg=omg)])

        # 云台旋转：自瞄接管时不叠加手动角速度
        if not gimbal.auto_aiming:
            omg = np.zeros(3)
            for key, vec in self.gimbal_rot_keys.items():
                if key in self.pressed_keys:
                    omg += vec
            if float(np.linalg.norm(omg)) > 1e-9:
                mm.add_intents(gimbal, [self._make_intent(omg=omg)])

    @staticmethod
    def _make_intent(vel=None, omg=None):
        """一个意图同时携带平移与旋转分量，两者都是三维向量。"""
        tar_vel = np.zeros(3) if vel is None else np.asarray(vel, float)
        tar_omg = np.zeros(3) if omg is None else np.asarray(omg, float)

        def intent(snapshot, t, dt):
            nonlocal tar_vel, tar_omg
            snapshot.tar_vel += tar_vel
            snapshot.tar_omg += tar_omg

        return intent

    # ------------------------------------------------------------ 单键
    def handle_single_key(self, key: int, mod: int = 0) -> None:
        """所有一次性动作的唯一入口。

        `mod` 是 KEYDOWN 事件自带的修饰键掩码（SDL 给的当场状态），
        只用它判 Shift —— 不维护"谁按着"的状态，就不会出现粘键。
        """
        # 1：切换受控车。整个键位表里，这个键只有这一种语义。
        if key == pg.K_1:
            robots = self.simulator.robot_manager.robots
            if len(robots) <= 1:
                # 只有一辆（或没有）时，"切换"在画面上什么都不会变，
                # 很容易被误读成"按了没反应/又冒出一辆"。这里明说一句。
                self._note("切换受控车", f"场上只有 {len(robots)} 辆，没有可切换的对象")
                return
            self.simulator.robot_manager.switch_control_robot()
            controlled = self.simulator.robot_manager.controlled_robot
            if controlled is not None and controlled in robots:
                self._note("切换受控车", f"第 {robots.index(controlled) + 1} / {len(robots)} 辆")
            # 定点演示里换车：钉住的应是新的受控车，云台改看另一辆
            if self.hold_demo:
                self._apply_hold_demo()
            return

        # F1~F6：造；按住 Shift 是删。F1~F4 对应车，F5/F6 对应前哨/符。
        if key in self.create_keys:
            entity_type = self.create_keys[key]
            shifted = bool(mod & pg.KMOD_SHIFT)
            if not shifted:
                self._create(entity_type)
            elif key in self.remove_slot_keys:
                self._remove_robot_at(self.remove_slot_keys[key])
            else:
                self._remove_device(entity_type)
            return

        func = self.spec_key_func_map.get(key)
        if func is not None:
            func()

    # ------------------------------------------------------------ 车队增删
    def _create(self, entity_type: EntityType) -> None:
        """造一个实体。车走 RobotManager，装置走 DeviceManager —— 两个管理器各自记账。"""
        if entity_type in (EntityType.Outpost, EntityType.Rune):
            self.simulator.device_manager.add_device(entity_type)
            self._note(f"创建 {entity_type.name}")
        else:
            self.simulator.robot_manager.add_robot(entity_type)
            self._note(f"创建 {entity_type.name}",
                       f"{len(self.simulator.robot_manager.robots)} 辆")

    def _remove_robot_at(self, index: int) -> None:
        """按车队顺序删第 index 辆（从 0 数）。越界就什么也不做，并说明原因。"""
        robots = self.simulator.robot_manager.robots
        if not (0 <= index < len(robots)):
            self._note("删除失败", f"没有第 {index + 1} 辆")
            return
        self.simulator.robot_manager.remove_robot(index)
        self._note(f"删除第 {index + 1} 辆",
                   f"剩 {len(self.simulator.robot_manager.robots)} 辆")
        # 定点演示里删掉的如果正是靶车，云台会对着一个已经不存在的对象，
        # 重新挑一次靶（场上没别的车就自动补一辆）。
        if self.hold_demo:
            self._apply_hold_demo()

    def _remove_device(self, entity_type: EntityType) -> None:
        self.simulator.device_manager.remove_device(entity_type)
        self._note(f"删除 {entity_type.name}")

    # ------------------------------------------------------------ 状态反馈
    def _note(self, action: str, detail: str = "") -> None:
        """记下最近一次会改动车队的键盘动作。

        为什么要有：主视图是跟随视角，切车时相机跟着跳，"多了一辆"和"相机换了个
        跟拍对象"在画面上长得一模一样。把它写到 last_action，界面上就能直接看到
        "刚才发生的是创建还是切换"，不用靠猜。同时打一份到终端。
        """
        self.last_action = f"{action}" + (f" · {detail}" if detail else "")
        # flush：stdout 重定向到文件时默认是块缓冲，出问题翻日志会一行都没有。
        print(f"[Keyboard] {self.last_action}", flush=True)

    # ------------------------------------------------------------ 特殊动作
    def _reset(self) -> None:
        """R：软重置（由 Simulator 统一调度各管理器）。"""
        # 定点演示是入场状态，不属于"场上谁的物理"，所以要在这里自己收干净，
        # 不然 R 之后射手还是钉着的、方向键还在开那辆已经不存在的靶车。
        self.hold_demo = False
        self.simulator.robot_manager.hand_driven = None
        self.simulator.reset()

    def _instant_stop(self) -> None:
        """Space：急停底盘。云台不受影响 —— 自瞄或手动接管继续驱动它。"""
        robot = self.simulator.robot_manager.controlled_robot
        if robot is not None:
            self.simulator.motion_manager.instant_stop(robot.chassis)

    def _toggle_trans_frame(self) -> None:
        """H：切换底盘平移参照——车头系（↑ 朝车头）/ 场地系（↑ = 世界 +x）。"""
        self.trans_frame = "field" if self.trans_frame == "body" else "body"

    def _toggle_auto_aiming(self) -> None:
        robot = self.simulator.robot_manager.controlled_robot
        if robot is None:
            return
        robot.gimbal.switch_auto_aiming()
        state = "开" if robot.gimbal.auto_aiming else "关"
        if self.hold_demo:
            # 定点演示里这一下是"交接"：开了就把云台交给算法跟，关了退回仿真跟
            self._note("定点演示", f"自瞄{state} · "
                                   + ("算法跟瞄" if robot.gimbal.auto_aiming else "仿真跟瞄"))
        else:
            self._note("自瞄", state)
    def _toggle_auto_fire(self) -> None:
        robot = self.simulator.robot_manager.controlled_robot
        if robot is None:
            return
        robot.gimbal.switch_auto_fire()
        self._note("自动开火", "开" if robot.gimbal.auto_fire else "关")

    def _toggle_manual_trigger(self) -> None:
        self.simulator.bullet_manager.switch_manual_trigger()

    def _cycle_preset(self) -> None:
        """KP7：目标机动预设循环（只作用于非受控底盘）。"""
        self.simulator.motion_manager.set_preset()

    def _toggle_curve_panel(self) -> None:
        self.simulator.render_manager.switch_curve_panel()

    def _toggle_traj_panel(self) -> None:
        """T：弹道剖面面板开关（画的是当前枪口指向那条弹道）。"""
        visible = self.simulator.render_manager.switch_traj_panel()
        self._note("弹道面板", "开" if visible else "关")

    # ------------------------------------------------------------ 定点演示
    def _toggle_hold_demo(self) -> None:
        """P：定点演示 —— 射手不动、靶车由你用方向键开、射手的视野始终对着它。"""
        self.hold_demo = not self.hold_demo
        if self.hold_demo:
            self._apply_hold_demo()
        else:
            sim = self.simulator
            for robot in sim.robot_manager.robots:
                sim.motion_manager.set_hold(robot.chassis, False)
                sim.motion_manager.set_aim_target(robot.gimbal, None)
            sim.robot_manager.hand_driven = None
            sim.motion_manager.set_preset("static")
            self._note("定点演示", "关（方向键重新开射手）")

    def _apply_hold_demo(self) -> None:
        """把"定点演示"的三个条件落到场上：钉住射手、把方向盘交给靶车、云台看靶。

        这三个动作必须一起做，少一个画面就不对：
            · 只钉射手，靶车没人开 -> 静止靶，看不出跟瞄；
            · 只交出方向盘，射手没钉 -> 一按方向键自己也被推着走；
            · 云台没人管 -> 靶车开出视场，相机就拍不到它了。
        """
        sim = self.simulator
        robot = sim.robot_manager.controlled_robot
        if robot is None:
            self.hold_demo = False
            self._note("定点演示", "先按 F1/F2 造一辆车")
            return

        mm = sim.motion_manager
        # 1) 射手钉死（换车以后要重新钉新的那辆，旧的解钉）
        for other in sim.robot_manager.robots:
            mm.set_hold(other.chassis, other is robot)
            mm.set_aim_target(other.gimbal, None)
        mm.set_hold(robot.chassis, True)

        # 2) 场上没有靶车就造一辆在 3 m 处（用户不用先按 F2）
        target = next((r for r in sim.robot_manager.robots if r is not robot), None)
        if target is None:
            sim.robot_manager.add_robot("infantry",
                                        np.array([3.0, 0.0, 0.0]), np.zeros(3))
            target = sim.robot_manager.robots[-1]

        # 3) 方向盘交给靶车：键盘意图打到它身上，预设保持 static 别抢
        sim.robot_manager.hand_driven = target
        mm.set_preset("static")

        # 4) 云台看靶：自瞄关着时由仿真直接对准，开了就让算法跟（互斥）
        mm.set_aim_target(robot.gimbal, target)

        # 跟瞄方式同时在 HUD 的 HAND 段显示，这里只留最短的一句，避免 最近动作 折行
        self._note("定点演示", "射手锁定 · 方向键开靶车")

    def _cycle_curve_preset(self) -> None:
        self.simulator.render_manager.cycle_curve_preset()

    def _switch_rune_mode(self) -> None:
        self.simulator.device_manager.switch_rune_mode()

    def _trigger_rune(self) -> None:
        self.simulator.device_manager.trigger_rune()