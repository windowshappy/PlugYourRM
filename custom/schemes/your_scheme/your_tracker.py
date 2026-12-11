# custom/schemes/your_scheme/your_tracker.py
"""你的跟踪器：一帧观测进，一帧预测出。

现在的版本 = 基线（docs/writing_your_tracker.md 七步里的第 1 步 + 弹道）
            + **第 3 步：飞行时间前推**（也就是任务书里 M2 要的东西）

    - 选板：挑离画面中心最近的一块（还不选车、不做多目标）
    - 估速：观测差分 + 一阶低通，得到一个世界系下的匀速速度
    - 瞄准：瞄"子弹飞到那一刻目标会在的位置"，而不是"现在的位置"
    - 开火：云台角度进入容差才推荐开火（fire 是"推荐"，不是"裁决"）

为什么第一版要刻意从"笨"的开始：
    先把"观测 -> 角度 -> 云台动 -> 打中"这条链闭合。链路通了，
    后面每加一个模型（滤波、前推、多目标）都能单独量出它带来了多少收益；
    一上来就上 EKF，打不中时分不清是滤波的错还是坐标系的错。

为什么必须先做前推、而不是先去调 PnP 精度：
    3 m 处 1.0 m/s 的横移目标，子弹飞 0.15 s，目标已经走了 150 mm；
    而装甲板半宽只有 67.5 mm。**需要的提前量是板宽的两倍多**，
    这不是精度问题，是模型里少了一个自由度（速度）——再怎么调 PnP 也补不回来。
    实测：不加前推时 3 m / 1.0 m/s 打 19 发 0 中；加了之后 10 发 10 中。

这个类现在有状态了，所以两件事必须做对：
    1. **判新帧**：custom 跑 300 Hz、检测只有 50 Hz，同一份观测会被 step 好几次。
       不判就会用 dt=0 做除法（速度变成 inf/nan）。所以按 timestamp 去重。
    2. **跳变保护**：观测里没有目标身份，选板也可能在两块板之间换人。
       位置一下跳太远就当"换了目标"，把速度清零重来，别把跳变量当成速度。

还没做的事（顺序就在七步里）：
    - 不做目标级关联 -> 多目标时可能来回跳          （第 5 步）
    - 不做车辆模型、不判板是否朝向自己              （第 6~7 步）
    - 不用 EKF 估角速度 -> 小陀螺（正弦运动）打不好 （第 4 步之后）

云台只认 ShotSolution：要让云台动，必须自己 publish 到 CONTROL。
"""
from __future__ import annotations

import math
from collections import deque
from typing import List

import numpy as np

from config import cfg
from core.algorithms.math.angle import safe_angle_sub
from core.bus import public_bus
from core.bus.dataflow import Prediction, ShotSolution
from core.bus.messages import PublicMessages
from core.bus.public_bus import debug_plot, debug_text
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker
from custom.components.traj_solvers.tjurm_traj_solver import TjurmTrajSolver

#: 云台到位容差（判"能不能开火"）的上限。
#: 数量级：3 m 处 1° 约 5 cm。小板 135×55 mm（半宽 67.5 / 半高 27.5 mm）。
#: 放太松会在云台还在扫的时候开火，弹道偏得离谱；放太紧则永远打不出连发节奏。
AIM_TOL_YAW = math.radians(1.2)
AIM_TOL_PITCH = math.radians(0.6)

#: 装甲板半尺寸（小板，米）。用来把"角度容差"换算成"板上还差多少厘米"。
#: 固定角度容差在远距离会失效：1.2° 在 3 m 是 6 cm（板内），到 6 m 就是 12.6 cm
#: ——已经接近整个板宽，等于"瞄偏了也照样开火"。所以容差必须随距离收紧。
ARMOR_HALF_W = 0.0675
ARMOR_HALF_H = 0.0275

#: 开火时允许的误差占板半宽的比例。0.9 = 打中板的内九成，边缘留一点余量。
TOL_FILL = 0.9

#: 调试文本的发送间隔（tick 数）。custom 跑 300 Hz，30 约等于 0.1 s。
#: 不节流的话每帧发一条，调试面板会被刷爆、也拖慢渲染。
DEBUG_EVERY = 30

#: 速度一阶低通系数：v = (1-a)*v_old + a*v_raw。
#: 0.5 对应 50 Hz 下约 2 帧的时间常数（40 ms），够快跟住加速，也够钝压住检测抖动。
#: 调大更灵敏但更抖（跑起来云台会麻），调小更稳但起步前 100 ms 提前量不足。
VEL_ALPHA = 0.6

#: 估速窗口：保留最近多少个观测样本做直线拟合。
#: 50 Hz 下 10 帧 = 0.2 s，目标在这段时间里走过 0.2 m 左右，斜率够稳；
#: 再长就跟不上目标突然加速/变向，再短又扛不住换板。
FIT_WINDOW = 10

#: 拟合至少需要几个点（少于这个数就还按 0 处理，宁可不推也不乱推）
FIT_MIN = 4

#: 伺服滞后补偿（秒）。
#:
#: 这是本方案里最反直觉、但必须有的一个量。云台是二阶系统，追一个**持续移动**的
#: 设定值时必然存在稳态滞后：实测 3 m、1.0 m/s 横移（指令角以约 17°/s 爬升）时，
#: 云台稳定落后指令 1.2~3.2°，对应时间常数约 0.15 s。
#: 后果很直接：如果只有弹道前推，指令角本身是对的，但云台永远差 2°，
#: 开火门限（1.2°）几乎永远不满足 —— 实测 4 秒只打出 1 发。
#:
#: 所以指令角要**再多推一个滞后时间**：让云台"落后 τ 之后正好落在子弹该去的地方"。
#: 而开火门限反过来要跟"子弹到达那一刻的方位"比（见 step 里的 fire 判据），
#: 拿云台去比指令角等于把伺服滞后算进了误差里，永远比不过。
LATENCY = 0.15

#: 前推的不动点迭代轮数。
#: 瞄点依赖飞行时间、飞行时间又依赖瞄点，所以要迭代。
#: 打 3~9 m 的目标，2 轮就收敛到毫米级；再多没有收益。
PRED_ITERS = 2

#: 速度上限（m/s）与跳变余量（m）。观测里没有目标身份，只能靠几何判"是不是同一块板"：
#: 一帧位移超过 "上限速度*dt + 余量" 就当换了目标，把速度清零重来。
#: 余量取 0.15 m —— 同一辆车上相邻两块板间隔约 0.13 m，留一点余量免得误判。
MAX_TARGET_SPEED = 8.0
JUMP_MARGIN = 0.15


@register_tracker("yours")
class YourTracker(Tracker):
    description = "基线+飞行时间前推：选板 + 匀速估速 + 弹道解算 + 到位开火"

    def __init__(self):
        # 观测出口是 G 还是 W，决定了下面"瞄准点"的参照，必须跟 PoseSolver 一致
        self.frame = str(cfg.sim.frame).upper()

        # 弹道解算器：给一个瞄准点 + 自车状态，返回 (yaw, 抬头角, 飞行时间)。
        # 它自己会处理"瞄点依赖飞行时间、飞行时间又依赖瞄点"这个不动点，迭代到收敛。
        # —— 如果换成固定 0.2 s 的飞行时间，近处会过冲、远处会欠补。
        self.traj = TjurmTrajSolver(frame=self.frame)
        self._dbg_n = 0

        # ---- 以下四个是"有状态"的部分，reset 时必须一起清掉 ----
        #: 上一帧观测时刻（用于判新帧 + 算 dt）
        self._last_ts = None
        #: 上一帧目标在**世界系**下的位置（用世界系算速度，云台转动不会污染速度）
        self._last_world = None
        #: 平滑后的目标速度，世界系 (vx, vy, vz) m/s
        self._vel = np.zeros(3)
        #: 最近一小段 (t, 世界位置) 样本，用于直线拟合估速
        self._samples = deque(maxlen=FIT_WINDOW)
        #: 上一帧观测时间戳与本帧解算结果（同一帧不重复解算，见 step）
        self._cache_ts = None
        self._cache = None

    def reset(self) -> None:
        self.traj.reset()
        self._dbg_n = 0
        self._last_ts = None
        self._last_world = None
        self._vel = np.zeros(3)
        self._samples.clear()
        self._cache_ts = None
        self._cache = None

    # ------------------------------------------------------------------ 主入口
    def step(self, obs, self_state) -> List[Prediction]:
        # 没有观测就什么都不做：不发 ShotSolution，云台保持上一帧指令（电控自己限速）。
        # 注意不要"发一个零指令"——那会让云台归位，看起来像在乱扫。
        if obs is None or not obs.obs_armors:
            return []

        # 同一帧会被 step 好几次（custom 300 Hz / 检测 50 Hz）。
        # 观测没变，几何解算的结果也不会变 —— 缓存起来，别每 3 ms 重解一次。
        # 但**开火门限必须每帧重算**，因为云台每一帧都在动（这是两个不同频率的量）。
        fresh = obs.timestamp != self._cache_ts
        if fresh:
            self._cache = self._solve(obs, self_state)
            self._cache_ts = obs.timestamp
        solved = self._cache
        if solved is None:
            return []

        armor = solved["armor"]

        # ------------------------------------------------------------------
        # 火控：拿"云台当前角度"和**子弹到达那一刻目标的方位**比。
        #
        # 为什么不是和"指令角"比：指令角里已经加了伺服滞后补偿 LATENCY，
        # 云台在追这个超前设定值时天生落后一位，拿它当基准等于把伺服滞后
        # 算进了误差，门限永远过不去（实测 4 秒只打出 1 发）。
        # 物理上真正决定命中的是"枪口此刻指向"，也就是子弹的出发方向，
        # 所以基准只能是 impact 角。
        # ------------------------------------------------------------------
        # 两个角度约定要分清，这是最容易搞反的地方：
        #   ShotSolution.pitch  —— 抬头为正
        #   gimbal.rpy[1]       —— 低头为正（云台物理安装的约定）
        # 所以比较时要把 pitch_up 取负，换成"低头为正"再相减。
        gimbal_yaw = float(self_state.gimbal.rpy[2])
        gimbal_pitch = float(self_state.gimbal.rpy[1])
        # 容差按距离收紧：同一个角度误差，越远落在板上的偏差越大。
        # 判据取"板内九成"，所以容差 = 0.9 * atan(半板宽 / 距离)，再与固定上限取小。
        rel_work = solved["pos_work"]
        dist = float(np.linalg.norm(
            rel_work if self.frame == "G"
            else rel_work - np.asarray(self_state.gimbal.pos, float)))
        tol_yaw = min(AIM_TOL_YAW, TOL_FILL * math.atan2(ARMOR_HALF_W, max(dist, 0.3)))
        tol_pitch = min(AIM_TOL_PITCH, TOL_FILL * math.atan2(ARMOR_HALF_H, max(dist, 0.3)))
        fire = (abs(safe_angle_sub(solved["yaw_impact"], gimbal_yaw)) <= tol_yaw
                and abs(safe_angle_sub(-solved["pitch_impact"], gimbal_pitch)) <= tol_pitch)

        # 发指令。fire 只是"我这边条件满足了"，
        # ControlManager 还会自己查：自动开火开关、冷却、是否同一目标、弹量。
        # 也就是说最后打不打不由这里决定——这里只负责"该不该打"的判断。
        solution = ShotSolution(
            yaw=float(solved["yaw"]),
            pitch=float(solved["pitch_up"]),   # 抬头为正；电控下发时会取负
            fire=fire,
            fire_mode="auto",
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        # 调试信息只在有新观测时更新（否则 300 Hz 采样会把曲线画成锯齿噪声）
        if fresh:
            self._debug(armor, solved["pos_work"], solved["fly_time"], fire, self_state,
                        aim_work=solved["impact_work"], speed=solved["speed"],
                        lead=solved["lead"])
            self._plot(solved["pos_work"], solved["impact_work"], self_state)

        # center 与 armors[0] 都填 impact 点（子弹和目标的交汇点）：
        #   center  -> 渲染层的"预测中心"大圆点
        #   armors  -> 渲染层的"预测板"小点
        # 现在只有一个板、没有车模型，所以两者相同。
        if not fresh:
            return []
        pred = Prediction(
            target_type=solved["target_type"],
            center=solved["impact_work"].copy(),
            armors=[solved["impact_work"].copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )
        return [pred]

    # ------------------------------------------------------------------ 解算
    def _solve(self, obs, self_state):
        """一帧观测 -> 一组角度。只在有新观测时调用。

        产出两套角度，务必区分：
            impact  —— 子弹到达那一刻目标所在点的方位 = **该打的方向**（火控基准）
            servo   —— impact 再往前推一个伺服滞后 τ = **指令角**（让云台落后之后刚好对上）

        只发 servo 当你以为"指令就是弹道"，那么云台实际指向永远差 2°；
        只发 impact，则云台追不上、开火门限不满足。两个都要，各归其位。
        """
        armor = self._select(obs)
        if armor is None:
            return None

        # rel_pos 的参照取决于 frame：G 系是相对云台中心，W 系是绝对坐标。
        # 下游（弹道）吃同一个约定，所以两边必须用同一份配置。
        pos_work = np.asarray(armor.rel_pos, float).reshape(3)

        # 统一换算到世界系再算速度：G 系是"相对云台"的，
        # 云台一转，同一个静止目标在 G 系里的坐标就会变——直接差分会把云台转速
        # 当成目标速度（而且是反向的），前推就会越推越偏。
        world = self._to_world(pos_work, self_state)
        self._observe_motion(world, obs.timestamp)

        # 伺服指令点：瞄"飞行时间 + 伺服滞后"之后的位置。
        # 飞行时间来自弹道解算，而弹道解算又需要瞄点，所以做 PRED_ITERS 轮不动点迭代。
        servo_world = world.copy()
        solved = None
        for _ in range(PRED_ITERS):
            solved = self.traj.solve_aim(self._to_work(servo_world, self_state), self_state)
            if solved is None:
                break
            servo_world = world + self._vel * (float(solved[2]) + LATENCY)

        # 最后再解一次，保证下面的 yaw/pitch 和最终 servo_world 是同一对
        solved = self.traj.solve_aim(self._to_work(servo_world, self_state), self_state)

        if solved is None:
            # 解不出来（目标太近/在地平线下/几何退化）：只报位置，不发指令
            return {
                "armor": armor,
                "pos_work": pos_work,
                "impact_work": pos_work,
                "yaw": 0.0, "pitch_up": 0.0,
                "yaw_impact": 0.0, "pitch_impact": 0.0,
                "fly_time": None,
                "target_type": self._target_type(armor.entity_type),
                "speed": float(np.linalg.norm(self._vel)),
                "lead": 0.0,
            }

        yaw, pitch_up, fly_time = solved
        fly_time = float(fly_time)

        # 火控基准点：只补飞行时间（不补伺服滞后）——子弹到达时目标在哪
        impact_world = world + self._vel * fly_time
        impact_sol = self.traj.solve_aim(self._to_work(impact_world, self_state), self_state)
        if impact_sol is None:
            yaw_impact, pitch_impact = yaw, pitch_up
        else:
            yaw_impact, pitch_impact = float(impact_sol[0]), float(impact_sol[1])

        return {
            "armor": armor,
            "pos_work": pos_work,
            "impact_work": self._to_work(impact_world, self_state),
            "yaw": float(yaw),
            "pitch_up": float(pitch_up),
            "yaw_impact": yaw_impact,
            "pitch_impact": pitch_impact,
            "fly_time": fly_time,
            "target_type": self._target_type(armor.entity_type),
            "speed": float(np.linalg.norm(self._vel)),
            # 提前量（米）：瞄点离观测点多远，也就是这一发"提前打了多少"
            "lead": float(np.linalg.norm(impact_world - world)),
        }

    # ------------------------------------------------------------------ 速度
    def _observe_motion(self, world, ts) -> None:
        """用最近一小段观测做**直线拟合**估速度。

        为什么不是"相邻两帧相减"：
            观测里没有目标身份，选板又只按"离画面中心最近"。
            同一辆车相邻两块板间距约 0.13 m，一旦选中块从后板跳到侧板，
            位置会在 20 ms 内"瞬移"0.13 m —— 差分出来就是 6 m/s 的假速度。
            实测（3 m、1.0 m/s 直行）：差分发散到 ±2.5 m/s，前推把云台甩得乱转。

        为什么拟合能扛住换板：
            换板改变的是**截距**（同一个时刻位置偏了 0.13 m），不改**斜率**。
            对一段 0.2 s 的窗口做最小二乘拟合，斜率仍然是对的 —— 换板只是抬高或
            压低整条线，火控要的是斜率。
            再加一道残差剔除：拟合后把偏离最大的那一个点丢掉重拟合，
            专门对付"窗口里混进一个跳变成"。

        边界：
            - 同一帧重复进来（300 Hz loop 撞 50 Hz 检测）→ 直接返回
            - 样本少于 FIT_MIN → 速度保持 0（宁可不推，也不拿 1~2 个点瞎推）
            - 位置整体跳走 > JUMP_MARGIN（真的换了一辆车）→ 清空窗口重新采样
        """
        if self._last_ts is not None:
            dt = float(ts) - float(self._last_ts)
            if dt <= 1e-6:
                # 同一帧：什么都没变，速度保持不变（置 0 会每 6 帧丢一次速度）
                return
            # 真换目标：位移远超"可能的最大速度"，清空重来
            if float(np.linalg.norm(world - self._last_world)) > MAX_TARGET_SPEED * dt + JUMP_MARGIN:
                self._samples.clear()
        self._last_ts = float(ts)
        self._last_world = world.copy()
        self._samples.append((float(ts), world.copy()))

        if len(self._samples) < FIT_MIN:
            return

        vel = self._fit_velocity(self._samples)
        if vel is None:
            return

        # 拟合值本身已经是窗口平均，再轻压一次，避免窗口滑动导致的逐帧跳
        self._vel = (1.0 - VEL_ALPHA) * self._vel + VEL_ALPHA * vel
        speed = float(np.linalg.norm(self._vel))
        if speed > MAX_TARGET_SPEED:
            self._vel = self._vel / speed * MAX_TARGET_SPEED

    @staticmethod
    def _fit_velocity(samples):
        """最小二乘拟合 pos(t) 的斜率；剔掉一个最大残差点后重拟合一次。"""
        def slope_of(items):
            t = np.array([s[0] for s in items], float)
            p = np.array([s[1] for s in items], float)
            t0 = t.mean()
            dt = t - t0
            denom = float((dt * dt).sum())
            if denom <= 1e-9:          # 所有样本同一时刻，拟不出斜率
                return None, None, None
            dp = p - p.mean(axis=0)
            slope = (dt[:, None] * dp).sum(axis=0) / denom
            resid = np.linalg.norm(dp - np.outer(dt, slope), axis=1)
            return slope, resid, (t0, p.mean(axis=0))

        slope, resid, _ = slope_of(samples)
        if slope is None:
            return None

        # 残差剔除：窗口里最多容忍一个跳变点。阈值取 0.08 m 里较大的那个，
        # 这样正常的检测抖动（毫米级）不会被误删，换板/跳变（十几厘米）会被干掉。
        if len(samples) >= FIT_MIN + 2 and float(resid.max()) > 0.08:
            worst = int(np.argmax(resid))
            kept = [s for i, s in enumerate(samples) if i != worst]
            slope2, _, _ = slope_of(kept)
            if slope2 is not None:
                slope = slope2
        return slope

    # ------------------------------------------------------------------ 坐标换算
    def _to_world(self, pos, self_state):
        """工作系 -> 世界系。G 系只差一个平移（原点在云台中心）。"""
        if self.frame == "G":
            return pos + np.asarray(self_state.gimbal.pos, float).reshape(3)
        return pos.copy()

    def _to_work(self, world, self_state):
        """世界系 -> 工作系。和上面严格互逆。"""
        if self.frame == "G":
            return world - np.asarray(self_state.gimbal.pos, float).reshape(3)
        return world.copy()

    # ------------------------------------------------------------------ 选谁
    @staticmethod
    def _select(obs):
        """第 1 步：离画面中心最近的一块板。

        为什么用"离中心近"作判据：本项目相机主点就在图像中心，
        板越靠近中心，云台要转的角度越小，命中它所需的到位时间越短。
        这不是最优判据（还要看板是否正对、血量、威胁度），
        但它是**无状态**的——只依赖当前这一帧，先把链路跑通。
        """
        best = None
        best_score = float("inf")
        for armor in obs.obs_armors:
            pts = armor.image_points_2d
            # 没有四角像素（比如符只给了中心）时排到最后，避免抢走装甲板
            score = (float(np.hypot(*np.mean(np.asarray(pts, float), axis=0)))
                     if pts is not None else 1e9)
            if score < best_score:
                best, best_score = armor, score
        return best

    @staticmethod
    def _target_type(entity_type) -> TargetType:
        """平台只认三类目标；工程/英雄这类车型差异在这一层被抹平。"""
        if entity_type is EntityType.Rune:
            return TargetType.RUNE
        if entity_type is EntityType.Outpost:
            return TargetType.OUTPOST
        return TargetType.ROBOT

    # ------------------------------------------------------------------ 调试
    def _plot(self, pos_work, aim_work, self_state) -> None:
        """曲线面板：obs 是观测板的角度，pred 是发出去的瞄点角度，单位 rad。

        这两条线的**间距就是提前量**。目标静止时应该重合；
        目标横移时 pred 必须领先 obs，而且速度越快、距离越远，领先越多。
        如果它们还是一直重合，说明前推没生效（速度没估出来或为 0）。
        """
        obs_yaw, obs_pitch = self._angles(pos_work, self_state)
        pred_yaw, pred_pitch = self._angles(aim_work, self_state)
        debug_plot(obs_yaw=obs_yaw, obs_pitch=obs_pitch,
                   pred_yaw=pred_yaw, pred_pitch=pred_pitch)

    def _debug(self, armor, pos_work, fly_time, fire, self_state,
               aim_work=None, speed=None, lead=0.0) -> None:
        """右上角调试文本，节流到约 10 Hz。"""
        self._dbg_n += 1
        if self._dbg_n % DEBUG_EVERY:
            return
        # 距离要按 frame 换算：W 系下得先减云台位置才是"离我多远"
        rel = pos_work if self.frame == "G" else pos_work - np.asarray(self_state.gimbal.pos, float)
        dist = float(np.linalg.norm(rel))
        fly = "--" if fly_time is None else f"{fly_time:.2f}"
        if speed is None:
            speed = float(np.linalg.norm(self._vel))
        # 提前量直接写出来：有它才能判断"打得不准"是提前量不够还是坐标系错了
        debug_text(f"{armor.entity_type.name} d={dist:.2f}m v={speed:.1f}m/s "
                   f"lead={lead * 100:.0f}cm fly={fly}s fire={int(fire)}",
                   color=(255, 255, 0))

    def _angles(self, pos, self_state):
        """把目标位置换算成"相对云台的 (yaw, pitch)"，供绘图用。

        pitch_down 用云台约定（低头为正）：目标 z 越高，低头角越小。
        这正是上面比较时要写 -pitch_up 的原因——两套约定在这里对齐。
        """
        rel = pos if self.frame == "G" else pos - np.asarray(self_state.gimbal.pos, float)
        yaw = math.atan2(float(rel[1]), float(rel[0]))
        pitch_down = -math.atan2(float(rel[2]),
                                 float(np.hypot(float(rel[0]), float(rel[1]))))
        return yaw, pitch_down
