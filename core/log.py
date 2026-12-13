# core/log.py
"""统一日志开关：默认静默，`PYR_DEBUG=1` 才输出。

为什么默认静默：终端在这个项目里只是"启动器"，玩家看的是 pygame 窗口。
启动标记、每次造车/切车都往终端刷一行，真正的报错就会被冲掉 ——
所以默认一行都不打，需要排查时用环境变量把日志整体打开。

真正的异常不走这里（error）：它意味着"这一局跑不下去了"，必须留在终端上。
"""
from __future__ import annotations

import os
import sys

#: 环境变量里给 1/true/yes 就开日志；未设置、空串、0 都算关
DEBUG = os.environ.get("PYR_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def log(msg: str) -> None:
    """普通日志（启动标记、键盘动作…）。默认不打印。"""
    if DEBUG:
        print(msg, file=sys.stderr, flush=True)


def error(msg: str) -> None:
    """异常/致命提示：永远打印到 stderr。"""
    print(msg, file=sys.stderr, flush=True)
