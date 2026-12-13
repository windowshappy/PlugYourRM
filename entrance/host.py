# entrance/host.py
"""宿主循环：选择 -> 跑一局 -> 返回 -> 再选择。ESC 退出。

顺手做一层启动自检并打印阶段标记：这个项目最常见的"启动后没界面"
不是程序崩了，而是显示链路（WSLg / DISPLAY）或字体加载卡住，
两者都不报错、只表现为"什么都没出现"。有了这几个标记和一行环境摘要，
看一眼终端就知道卡在哪一步。
"""
import os
import sys

import pygame as pg

from entrance.selector import select
from entrance.session import Session


def _say(msg: str) -> None:
    """启动标记统一走 stderr 并立即刷出，重定向到日志时也不会丢。"""
    print(f"[启动] {msg}", file=sys.stderr, flush=True)


def _report_env() -> None:
    display = os.environ.get("DISPLAY", "(未设置)")
    wayland = os.environ.get("WAYLAND_DISPLAY", "(未设置)")
    runtime = os.environ.get("XDG_RUNTIME_DIR", "(未设置)")
    _say(f"DISPLAY={display}  WAYLAND_DISPLAY={wayland}  XDG_RUNTIME_DIR={runtime}")
    if display.startswith(":"):
        # 本地 X（WSLg 走这条）：socket 不在就说明这是"已经失效的旧会话环境"
        sock = f"/tmp/.X11-unix/X{display[1:]}"
        if not os.path.exists(sock):
            _say(f"警告：{sock} 不存在，DISPLAY 指向的 X 服务器已经没了。"
                 "这个终端多半是 WSL 重启前开的，关掉重开一个终端再跑。")


def run() -> int:
    _report_env()
    _say("导入 custom 实现…")
    import custom
    custom.ensure_registered()

    # 窗口居中：WSLg / 多显示器环境下，SDL 有时会把窗口摆到可视区之外
    # （表现就是"程序在跑，但屏幕上什么都没有"）。显式要求居中成本极低。
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")

    _say("初始化 pygame…")
    pg.init()
    # 显式关掉 SDL 的按键重复（默认就是关的，写出来是为了防止以后有人打开它：
    # 造车/切换这类一次性动作一旦被"按住重复"触发，表现就是"车无限多出来"）。
    pg.key.set_repeat(0)
    _say(f"显示驱动 {pg.display.get_driver()}，"
         f"桌面 {pg.display.Info().current_w}x{pg.display.Info().current_h}")

    try:
        while True:
            choice = select()
            if choice is None:
                return 0
            Session(*choice).run()
    except Exception:
        import traceback
        print("[启动] 异常退出：\n" + traceback.format_exc(), file=sys.stderr, flush=True)
        return 1
    finally:
        pg.quit()
