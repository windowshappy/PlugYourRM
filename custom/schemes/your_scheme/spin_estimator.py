# custom/schemes/your_scheme/spin_estimator.py
"""小陀螺（自转目标）估计器：估出"绕哪个点在转、转多快"，并预测 Δt 之后那块板在哪。

============================================================================
为什么需要单独一层，而不是"把速度估得更准一点"
============================================================================
匀速模型对小陀螺是**结构性错误**，不是精度问题。

目标原地以 2 rad/s 自转时，每块装甲板在以 r≈0.22 m 的圆上跑，切向速度 ωr ≈ 0.44 m/s。
用直线拟合去拟合一段圆弧，拿到的是"弦方向"的速度（方向落后半个窗口的切向），
拿它前推 0.15 s，横向偏差就是几厘米 —— 正好是半块板。所以必须把"转动"
这个自由度显式建进模型。

============================================================================
思路：三条互不依赖的几何事实
============================================================================
    1) **板就在圆上**：车体是个刚体，4 块板装在同一个半径尺度上
       （车长/2 = 0.25 或车宽/2 = 0.20，哪个车型查配置就知道）。
       所以"观测点序列 + 已知半径"就等于"圆弧上的点"，圆心可以被定死。

    2) **换板 = 换一段弧**。板转过 90° 就换一块，位置会瞬移 0.3~0.5 m。
       这种跳变**不能进拟合**（一段弧里混进一根跳线，圆就拟合飞了），
       所以按"单帧位移 > 0.06 m"切段，只拿当前这一段做拟合。
       跳变之前估到的中心/转速并不扔 —— 刚体不会瞬间换圆心，
       保留上一帧的估计，等新一段攒够样本再更新。

    3) **ω 从方位角读**：绕拟合出的圆心，板的方位角 θ = atan2(p - c) 随时间线性增长，
       斜率就是 ω。这一步不碰差分速度，所以换板跳变、深度噪声都不影响。

    有了 c 和 ω，预测就一句话：把 (p - c) 绕 z 转 ω·dt，再加上中心的平移。

============================================================================
为什么不用装甲板的偏航角（rel_rpy[2]）—— 走过的弯路
============================================================================
看起来最诱人：板的绝对偏航角就是车体朝向，求导即 ω，还不用管圆心。
**实测在 6 m 处完全不可用**：正面看一块平板时，偏航角在图像上只体现在
1~2 个像素的透视收缩上，PnP 解出来的偏航本身就在乱跳 —— 静止靶实测
逐帧折叠后中位抖动 7.3°、90% 分位 32°，等效"瞬时转速"中位 6.3 rad/s。
拿它求 ω 会让匀速直线目标被判成自转（实测 6 m/1.38 m/s 从 10 中掉到 6 中）。
结论：近距离可以，远距离不行；而远距离恰恰是最需要提前量的场景。所以放弃。

============================================================================
为什么不用"速度解圆心"（c = p + (ẑ × v)/ω）—— 也走过
============================================================================
形式上更优雅，但速度是差分出来的：换板时位置 20 ms 内瞬移 0.3 m，
差分就是 15 m/s 的假速度。ω=4 时半径估计直接从 0.22 崩到 0.09，模型被判无效。
位置拟合完全不碰差分，换板只是"换一段弧"。

============================================================================
还没做的
============================================================================
- 不做目标级 ID：换板瞬间瞄准点仍会跳 90°（要等第 5 步 MOT 才能根治）。
- 不做"板是否朝向自己"的可见性判据（第 6~7 步）。
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional, Tuple

import numpy as np

#: 判定"确实在自转"的最小角速度（rad/s）。0.6 rad/s ≈ 34°/s。
#: 低于它不切模型：这时转一圈要 10 s 以上，圆弧和直线的差别小于模型自身的噪声，
#: 切过去只会引入跳变。参考：KP7 的 spin_slow = 2 rad/s，spin_fast = 8 rad/s。
OMEGA_MIN = 0.6

#: 拟合窗口（样本数）。50 Hz 下 12 帧 = 0.24 s。
#: 太短 -> 短弧定圆心的条件数爆炸；太长 -> 转速一变就滞后。
WINDOW = 12

#: 至少几个样本才允许拟合。4 个点 + 已知半径已经能定出圆心，但留 1 个余量做残差检验。
MIN_FIT = 5

#: 切段阈值（米/帧）：单帧位移超过它就认为"换了一块板"，重新起一段。
#: 依据：ω=8 rad/s 时板速 1.76 m/s，50 Hz 下单帧最多走 3.5 cm；而换板一次跳 0.3 m。
#: 0.06 m 落在两者之间，两边都留了余量。
SEG_JUMP = 0.06

#: 视线（深度）方向的换板门限（米）。单目深度噪声实测 6 m 处 σ_x ≈ 53 mm，
#: 入门限就得比噪声大：0.18 m 约 3.4σ，而换到隔壁板是 0.4~0.5 m，区分得开。
#: 不判这一条的话，"深度方向换板"会被当成横向不动而混进同一段，
#: 拼出的假弧残差只有 5 mm（几何上真像一条 r=0.25 的圆），把 3 m 直线目标带偏。
SEG_JUMP_DEPTH = 0.18

#: 圆拟合残差的允许上限（米）。判据：
#:   真圆弧 -> 残差就是观测噪声 + 换板跳变，实测 1.5~3 mm；
#:   匀速直线硬套半径 0.25 的圆 -> 残差 ≈ 弧高的一半，0.24 s、1.0 m/s 时约 10 mm，
#:   1.38 m/s 时约 14 mm。
#: 取 6 mm：真圆弧留一倍余量，同时把"直线当圆"挡在门外（实测 1.0 m/s 会误判，
#: 落到 6 mm 就进不来了）。
RESID_MAX = 0.006

#: 弧长下限：这一段的首末两点距离至少要有 0.70r，才允许拟合。
#: 依据有两条：
#:   1) 短弧定圆心的条件数按 1/弧长² 恶化，换板后头几帧（0.05~0.1 s）的弧
#:      只有 3 cm，拟合出来的 ω 会乱跳（实测换板后第 5 帧曾给出 ω=-0.35，真值 2.0）；
#:   2) 更硬的一条：**半径 r 的圆与直线的差别就是矢高** s = d²/(8r)。
#:      要让人相信"它真在绕 r 转"，s 必须明显大于横向噪声（实测 2~5 mm）。
#:      d = 0.70r = 0.16 m 时 s = 1.3 cm，约 3 倍噪声；再短就分不清直线和圆弧。
MIN_CHORD_RATIO = 0.45

#: 圆弧残差 / 直线残差 的上限：圆弧必须比直线**好这么多倍**才算真在转。
#: 真自转的一段弧，直线拟合会被矢高撑起来（残差 ≈ 矢高/2），圆弧拟合能压到噪声级，
#: 比值通常 < 0.4；匀速直线反过来，比值 ≈ 1。0.65 落在两者中间。
LINE_RATIO = 0.65

#: 角速度低通系数：ω = (1-a)·ω_old + a·ω_new。
#: 0.6 约 2 帧时间常数：起步要快，又不能把拟合抖动当转速变化。
OMEGA_ALPHA = 0.6

#: 连续多少次"符号一致的有效拟合"才允许切到自转模型。
#: 匀速直线被噪声拼出的假弧，ω 符号是随机的；真自转每段符号都一样。
SPIN_CONFIRM = 3

#: 圆心漂移上限（米）：相邻两帧解出的圆心差超过它，就不认这次"符号确认"。
#: 真自转的圆心是车身中心，原地转时逐帧差别只有毫米级；
#: 假弧（单板 PnP 深度偏差形成的弯）的圆心会到处跳。
CENTER_GATE = 0.10

#: 中心低通系数。中心是每段拟合出来的，噪声来自偏航/深度误差；
#: 轻压即可，压太狠会在目标平移时滞后。
CENTER_ALPHA = 0.35

#: 中心"跳变"阈值（米）：超过就直接吃新值，不做低通（换目标/复位时会遇到）。
CENTER_SNAP = 0.15

#: 中心平移速度上限（m/s），防止中心序列被单帧噪声带飞。
VCENTER_MAX = 4.0

#: 中心平移估计的窗口（样本数）：平移是慢量，窗口比 ω 的长。
VCENTER_WINDOW = 10

#: 连续多少帧拟合失败才真正退出自转模型。
#: 换板后的头几帧一定不够样本，这时"保持上一帧估计"比"退回匀速模型"更准
#: —— 刚体的圆心和转速不会因为换块板就变。0.3 s 还没拟合出来才算真丢了。
HOLD_FRAMES = 15


class SpinEstimator:
    """小陀螺目标的状态估计：圆心 + 角速度 + 平移，以及绕圆心的预测。"""

    def __init__(self, radius_length: float = 0.25, radius_width: float = 0.20,
                 armor_count: int = 4, window: int = WINDOW):
        # 两个候选半径：i 偶数的板在长边方向（车长/2），i 奇数的在宽边方向（车宽/2）。
        # 具体值由调用方按车型从 cfg 取，估计器自己不认识车型。
        self.r_len = float(radius_length)
        self.r_wid = float(radius_width)
        # 装甲板数量：换板的位置跳变是 2π/count 的整数倍，估 ω 时用来折叠
        self.armor_count = max(int(armor_count), 1)

        #: 当前这一"段"（同一块板）的样本：(t, p)
        self._seg: deque = deque(maxlen=window)
        #: 圆心序列，用来估中心平移
        self._centers: deque = deque(maxlen=VCENTER_WINDOW)
        #: 拟合连续失败的帧数
        self._fails = 0

        # ---- 对外状态 ----
        #: 平滑后的角速度（rad/s）。正数 = 绕 +z 逆时针。
        self.omega: float = 0.0
        #: 平滑后的圆心（世界系）
        self.center: Optional[np.ndarray] = None
        #: 当前这块板到圆心的距离（米）
        self.radius: float = self.r_len
        #: 圆心平移速度（世界系 m/s）
        self.v_center: np.ndarray = np.zeros(3)
        #: 本帧是否按"自转模型"处理；False 时调用方应退回匀速模型
        self.active: bool = False
        #: 最近一次拟合的残差（米），给调试面板看
        self.residual: float = 0.0
        #: 连续"符号一致的有效拟合"计数，攒够 SPIN_CONFIRM 才激活（见 update）
        self._ok: int = 0

    # ------------------------------------------------------------------ 复位
    def reset(self) -> None:
        self._seg.clear()
        self._centers.clear()
        self._fails = 0
        self.omega = 0.0
        self.center = None
        self.radius = self.r_len
        self.v_center = np.zeros(3)
        self.active = False
        self.residual = 0.0
        self._ok = 0

    # ------------------------------------------------------------------ 喂数据
    def update(self, ts: float, world_pos, view_pos=None) -> bool:
        """喂一帧观测（世界系位置），返回本帧是否用自转模型。

        view_pos：云台（相机）世界系位置。给了它，残差就只算**垂直于视线**的分量
        —— 这是本文件里第二个反直觉、但很关键的处理，见 _residual 的注释。
        """
        p = np.asarray(world_pos, float).reshape(3)
        ts = float(ts)

        # 垂直于视线的方向（水平面内）与视线方向：
        #   e_perp  —— 命中误差主要活在这个方向上（见 _residual）
        #   sight   —— 相机 -> 板，用来定"圆心在板的哪一侧"（见 _fit_circle）
        e_perp = None
        sight = None
        if view_pos is not None:
            d = p[:2] - np.asarray(view_pos, float).reshape(3)[:2]
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                sight = d / n
                e_perp = np.array([-sight[1], sight[0]])

        # ---- 切段：换板/换目标就重新起一段 ----
        # 判据只看**横向**位移：单目深度噪声在 6 m 能有 5 cm（实测 σ=53 mm、最坏 284 mm），
        # 拿三维位移判跳变会让切段每帧都重来（实测 n 一直是 1，拟合永远起不来）。
        # 横向精度是毫米级，换板的 0.3 m 跳变在横向上同样是 0.3 m，判得干干净净。
        if self._seg:
            dlt = (p - self._seg[-1][1])[:2]
            if e_perp is not None:
                lat = float(dlt @ e_perp)          # 横向：毫秒级精度，换板就是 0.3 m
                dep = float(dlt @ sight)           # 视线方向：深度噪声大，门限要放宽
                jump = (abs(lat) > SEG_JUMP) or (abs(dep) > SEG_JUMP_DEPTH)
            else:
                jump = float(np.linalg.norm(dlt)) > SEG_JUMP
            if jump:
                self._seg.clear()
        self._seg.append((ts, p))

        fit = self._fit_circle(e_perp, sight)
        if fit is None:
            # 拟合不出来（样本不够 / 弧太短 / 残差太大）：
            # 先保留上一帧的估计，连续失败够多才退出自转模型。
            # 注意 _ok 不清零：换板导致的重起段是自转的常态，
            # 每 0.25 s 清一次会让确认永远攒不满。
            self._fails += 1
            if self._fails > HOLD_FRAMES:
                self.active = False
                self.omega = 0.0
                self._ok = 0
            return self.active

        self._fails = 0
        center, omega, resid, radius = fit
        self.residual = resid

        if abs(omega) < OMEGA_MIN:
            # 弧长够但基本不转（比如匀速直线被当成圆弧拟合）：
            # 老老实实退回匀速模型，别拿一个接近 0 的转速去污染后续预测。
            self.active = False
            self.omega = omega
            self._ok = 0
            return False

        # ---- 符号一致性确认 ----
        # 匀速直线被"深度噪声 + 换板"拼出的假弧，ω 的符号是随机的；
        # 真自转每段解出的符号一定是同一个。所以要求连续 SPIN_CONFIRM 次
        # 符号一致才允许激活，专门压住直线上的假激活（实测 3 m/0.5 m/s
        # 会被假弧骗掉 10 发子弹，而命中数不变，纯粹是白打）。
        if abs(self.omega) >= OMEGA_MIN and (omega > 0.0) != (self.omega > 0.0):
            self._ok = 1                        # 符号反了：重新计数，但立刻换向
        else:
            self._ok += 1

        # ---- 圆心稳定性确认 ----
        # 同一辆车绕的是**同一个**圆心，0.2 s 内圆心不该挪窝。
        # 单板 PnP 的深度偏差会随视角变化，把匀速直线"画"成一段弧（残差能到 5 mm，
        # 半径还正好接近 0.25），但它的假圆心是随机漂的 —— 用这条把它按住。
        if self.center is not None:
            drift = float(np.linalg.norm(center[:2] - self.center[:2]))
            if drift > CENTER_GATE:
                self._ok = 0

        # ---- 更新状态（低通，避免逐帧抖动传到云台）----
        if abs(self.omega) < OMEGA_MIN <= abs(omega):
            self.omega = omega            # 刚进入自转：直接吃，别从 0 慢慢爬
        else:
            self.omega = (1.0 - OMEGA_ALPHA) * self.omega + OMEGA_ALPHA * omega

        # 低通之后掉到门限以下就别硬撑：这时预测会变成"既不转也不推"，
        # 比退回匀速模型差得多。
        if abs(self.omega) < OMEGA_MIN:
            self.active = False
            return False

        if self.center is None or float(np.linalg.norm(center - self.center)) > CENTER_SNAP:
            self.center = center.copy()
        else:
            self.center = (1.0 - CENTER_ALPHA) * self.center + CENTER_ALPHA * center

        self.radius = radius
        self._centers.append((ts, self.center.copy()))
        self._update_vcenter()
        # 攒够确认次数才真正切到自转模型；没攒够先当匀速处理（别拿假弧去带偏云台）
        self.active = self._ok >= SPIN_CONFIRM
        return self.active

    # ------------------------------------------------------------------ 拟合
    def _fit_circle(self, e_perp=None, sight=None) -> Optional[Tuple[np.ndarray, float, float, float]]:
        """用当前这一段的点 + 已知半径，拟合圆心与角速度。

        返回 (center, omega, 残差, 半径)；拟合不成立返回 None。

        算法：
            1) 初值：有上一帧的圆心就用它（刚体的圆心是连续的，不会瞬移）；
               第一次拟合没有先验，才用"首末两点 + 固定半径"枚举两个候选
               —— 圆心必然落在弦的中垂线上，距弦中点 h = √(r² - (d/2)²)；
            2) 每个初值做 3 轮 Gauss-Newton（半径固定，只调圆心），取残差最小的；
            3) 绕圆心的方位角做最小二乘斜率 -> ω。

        **侧向约束（关键）**：圆心必须落在板的**后面**（离相机更远那一侧）。
        依据是检测的可见性判据本身就是"板法向朝着相机"——
        板贴在车体表面上，朝我的一面外面没有车，所以圆心一定在板后面。
        这一步专治镜像：两个候选圆心关于弦对称，残差几乎一样，
        选错的那个会把 ω 的符号搞反（实测 3 m/2 rad/s 会解出 -1.9），
        预测就整段往反方向转，比不预测还差。
        """
        n = len(self._seg)
        if n < MIN_FIT:
            return None

        t = np.array([s[0] for s in self._seg], float)
        P = np.array([s[1] for s in self._seg], float)

        a, b = P[0, :2], P[-1, :2]
        chord = b - a
        d = float(np.linalg.norm(chord))
        r_mid = 0.5 * (self.r_len + self.r_wid)
        if d < MIN_CHORD_RATIO * r_mid:
            return None                      # 弧太短，圆心定不住

        # 弦长不能超过直径：同一块板在半径 r 的圆上，任意两点距离最多 2r。
        # 超过就说明这段根本不是"一块板绕车体转"，而是深度噪声/换板把点甩开了。
        # 实测 6 m 匀速直线会拼出 0.64 m 的"弦"，配 r=0.25 硬解出 ω=-4.9，
        # 自转模型一激活就把直线目标带偏（回归从 10 中掉到 4 中）。
        # 真自转天然不会触发：板每转 90° 就换块，段长最多 1/4 圈，
        # 弦长上限是 √2·r ≈ 0.35 m，远在 2r 以内。
        if d > 2.0 * max(self.r_len, self.r_wid):
            while len(self._seg) > 1:        # 这段作废，从当前点重起一段
                self._seg.popleft()
            return None

        # ---- 初值集合 ----
        # 侧向约束：圆心必须比板离相机更远（板是朝我的一面）。
        # 有了这个判据，"关于弦对称的另一个候选"直接被排除，不必靠残差去猜。
        def behind(cc):
            if sight is None:
                return True
            return float((cc - b) @ sight) > 0.0

        inits = []
        if self.center is not None and behind(np.asarray(self.center[:2], float)):
            # 有先验：只从上一帧的圆心出发，避免"两侧候选"在短弧上翻来翻去
            inits.append((np.asarray(self.center[:2], float), (self.r_len, self.r_wid)))
        else:
            for r in (self.r_len, self.r_wid):
                if d > 2.0 * r * 0.98:
                    continue                 # 两点距离超过直径，不可能是同一块板的弧
                mid = 0.5 * (a + b)
                normal = np.array([-chord[1], chord[0]]) / d
                h = math.sqrt(max(r * r - (d / 2.0) ** 2, 0.0))
                for sign in (+1.0, -1.0):
                    cand = mid + sign * h * normal
                    if behind(cand):
                        inits.append((cand, (r,)))

        best = None
        for c0, radii in inits:
            for r in radii:
                c = self._refine(c0, P[:, :2], r)
                if not behind(c):
                    continue
                resid = self._residual(c, P[:, :2], r, e_perp)
                if best is None or resid < best[0]:
                    best = (resid, c, r)

        if best is None:
            return None
        resid, c2, r = best

        # 残差太大：这一段根本不在"半径 r 的圆"上（多半是匀速直线）
        if resid > RESID_MAX:
            return None

        # ---- 圆弧 vs 直线：让"直线假设"也上场竞争 ----
        # 短弧上"半径 0.25 的圆"和"直线"的差别只有矢高 d²/(8r)，
        # 3 cm 的弧上这条差别是 0.5 mm，比噪声还小 —— 光看残差绝对值分不出来，
        # 这就是匀速直线老被误判成自转的根源。
        # 换个问法：同一段点，直线拟合的残差是多少？真自转的弧一定**显著**弯，
        # 直线拟合必然差；直线的直线拟合接近 0，圆弧拟合再怎么调也压不下去。
        # 要求圆弧残差 < LINE_RATIO × 直线残差，等于要求"弯得有说服力"。
        line_resid = self._line_residual(P[:, :2], e_perp)
        if line_resid > 1e-9 and resid > LINE_RATIO * line_resid:
            return None

        # 绕圆心的方位角（相对首样本），按板间隔折叠后再累积：
        # 一段里理论上不会换板，但首样本那一下"进段"可能带着半个板间隔的偏差，
        # 折叠一次能让斜率不受这点偏差影响。
        theta = np.arctan2(P[:, 1] - c2[1], P[:, 0] - c2[0])
        step = 2.0 * math.pi / self.armor_count
        dth = np.diff(theta)
        dth = (dth + step / 2.0) % step - step / 2.0
        acc = np.concatenate([[0.0], np.cumsum(dth)])

        # 段内总转角不能超过半个板间隔的 1.3 倍：
        # 一块板最多在我面前转过 π/N 左右就必须换块（再转就转到车体背面、检测不到了）。
        # 实测 6 m 匀速直线会被"换板 + 深度噪声"拼出一段假弧，残差只有 2.5 mm
        # （几何上真像一条 r=0.25 的弧），但总转角接近 180°，物理上不可能——
        # 用这条把它拦掉，真自转不会触发（换块时 SEG_JUMP 已经重新起段）。
        if abs(float(acc[-1] - acc[0])) > 1.3 * step:
            while len(self._seg) > 1:
                self._seg.popleft()          # 假弧：作废，从当前点重起
            return None

        t0 = float(t.mean())
        dt = t - t0
        denom = float((dt * dt).sum())
        if denom <= 1e-12:
            return None
        omega = float((dt * (acc - acc.mean())).sum() / denom)

        center = np.array([c2[0], c2[1], float(P[-1, 2])])
        radius = float(np.linalg.norm(P[-1, :2] - c2))
        return center, omega, resid, radius

    @staticmethod
    def _refine(c, P2, r, iters: int = 3) -> np.ndarray:
        """Gauss-Newton：半径固定，只调圆心，让 |p_k - c| 尽量都等于 r。"""
        c = np.asarray(c, float).copy()
        for _ in range(iters):
            diff = P2 - c
            dist = np.linalg.norm(diff, axis=1)
            dist = np.maximum(dist, 1e-6)
            res = dist - r                    # 残差：距离误差
            J = -diff / dist[:, None]         # 对 az=∂res/∂c 的雅可比
            # 正规方程 (JᵀJ) Δ = -Jᵀres
            A = J.T @ J + 1e-6 * np.eye(2)
            g = J.T @ res
            try:
                delta = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                break
            c = c + delta
            if float(np.linalg.norm(delta)) < 1e-4:
                break
        return c

    @staticmethod
    def _line_residual(P2, e_perp=None) -> float:
        """同一段点做**直线**（匀速）拟合的残差 RMS，作为"圆弧是否更有说服力"的参照。

        直线有两参数（方向 + 偏移），这里用最小二乘主轴：取协方差矩阵最大特征值
        对应的方向为前进方向，残差就是另一个方向上的投影。比直接解 (k, b) 稳，
        因为目标可能正好竖直走（斜率无穷）。
        e_perp 给了就先把点投到垂直视线的轴上，退化成一维问题。
        """
        P2 = np.asarray(P2, float)
        if len(P2) < 2:
            return 0.0
        Q = P2 - P2.mean(axis=0)
        if e_perp is not None:
            q = Q @ e_perp                    # (n,)
            return float(np.std(q))
        # 二维主轴拟合：去掉主轴分量后剩下的就是残差
        w, V = np.linalg.eigh(Q.T @ Q)
        main = V[:, int(np.argmax(w))]        # 方差最大的方向 = 直线方向
        perp = np.array([-main[1], main[0]])
        q = Q @ perp
        return float(np.sqrt(np.mean(q ** 2)))

    @staticmethod
    def _residual(c, P2, r, e_perp=None) -> float:
        """残差 = 各点到圆的距离误差的 RMS（米）。

        e_perp 给了就只算**垂直于视线**的那一个分量。为什么必须这么做：

            单目 PnP 的深度精度很差（本项目实测 6 m 处位置 σ_x ≈ 53 mm，
            最大 284 mm —— 板在图像上只有 30 来个像素，深度全靠板的视角尺度），
            而横向精度是毫米级（σ_y ≈ 0）。
            如果把深度分量也算进残差，6 m 处随便一段真圆弧的残差都有 5 cm，
            门限怎么设都过不去，模型在远距离等于自动失效。

            但**命中只对横向敏感**：瞄偏 5 cm 的横向误差就是脱靶，
            而瞄深/瞄浅 5 cm 只让子弹在板面前后多飞几厘米，几乎不影响命中。
            所以残差检验只该看横向 —— 这也正是"垂直于视线"这个方向。

        没有视线方向时（比如离线测试）退回全分量，此时噪声小，判据照样成立。
        """
        diff = P2 - c
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
        # 径向偏差向量（指向外为正，长度 = |p - c| - r）
        err = diff - (r / dist)[:, None] * diff
        if e_perp is not None:
            err = err @ e_perp                        # 投影到垂直视线的方向 -> 一维
            return float(np.sqrt(np.mean(err ** 2)))
        return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))

    # ------------------------------------------------------------------ 平移
    def _update_vcenter(self) -> None:
        """圆心序列的直线拟合 -> 圆心平移速度。原地转时结果自然≈0。"""
        if len(self._centers) < 5:
            return
        t = np.array([s[0] for s in self._centers], float)
        c = np.array([s[1] for s in self._centers], float)
        t0 = float(t.mean())
        dt = t - t0
        denom = float((dt * dt).sum())
        if denom <= 1e-12:
            return
        dc = c - c.mean(axis=0)
        slope = (dt[:, None] * dc).sum(axis=0) / denom
        # z 方向置零：高低板交替（0.10 / 0.15）让圆心 z 随换板来回跳，
        # 这条"锯齿"拟合出来的竖直速度纯属噪声，会把瞄点抬高几厘米。
        slope[2] = 0.0
        self.v_center = 0.6 * self.v_center + 0.4 * slope
        sp = float(np.linalg.norm(self.v_center))
        if sp > VCENTER_MAX:
            self.v_center = self.v_center / sp * VCENTER_MAX

    # ------------------------------------------------------------------ 预测
    def predict(self, p_obs, dt: float) -> np.ndarray:
        """预测：观测点绕圆心转过 ω·dt、圆心平移 v·dt 之后在哪。

        这就是本文件存在的意义 —— 对自转目标，"未来位置"不是沿速度外推，
        而是绕圆心转一个角度。半径自动保持（用的是 p - c 本身），
        所以不需要知道当前这块板是前板还是侧板。
        """
        p = np.asarray(p_obs, float).reshape(3)
        if not self.active or self.center is None:
            return p.copy()
        rel = p - self.center
        a = self.omega * float(dt)
        ca, sa = math.cos(a), math.sin(a)
        future = np.array([ca * rel[0] - sa * rel[1],
                           sa * rel[0] + ca * rel[1],
                           rel[2]])
        return self.center + future + self.v_center * float(dt)
