# sim/render/resources.py
"""Resources：调色板 + 字体缓存。"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pygame as pg

_CJK_FONT_CANDIDATES = ("microsoftyahei", "msyh", "simhei", "simsun", "dengxian",
                        "notosanscjksc", "notosanssc", "wenquanyizenhei",
                        "sourcehansanssc", "arplumingcn", "uming")

#: 直接按路径找：pygame 枚举系统字体在某些环境（WSL / 精简容器）会超时，
#: 而 WSL 能直接读 Windows 的字体，不必另装。
#: **Linux 本地盘的文件排在前面，/mnt/c 垫在最后**：9p 读大字体文件会卡死，
#: 只有本地真找不到中文字体时才值得冒这个险。
_CJK_FONT_PATHS = (
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simsun.ttc",
)

_FONT_SUFFIXES = (".ttf", ".ttc", ".otf")
_assets_fonts = Path(__file__).resolve().parents[2] / "assets" / "fonts"

#: 用户本机字体目录（WSL 里**必须**先于 /mnt/c 用）。
#: 原因：/mnt/c 是 9p 文件系统，跨到 Windows 侧读一个 19 MB 的 msyh.ttc
#: 会卡在 p9_client_rpc 上，实测能僵住十几秒甚至更久——表现就是
#: "程序启动了但界面一直不出现"（进程 D 状态，窗口还没建）。
#: 把字体拷一份到 Linux 本地盘，读盘是毫秒级，问题彻底消失。
_LOCAL_FONT_DIRS = (
    Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    / "fonts" / "plugyourrm",
    Path.home() / ".fonts",
    Path.home() / ".local" / "share" / "fonts",
)

_cjk_path_checked = False
_cjk_path = None
_warned_no_font = False

#: ui.yaml 里没有对应键的两项
_EXTRA_CAMERA_VIOLET = (100, 100, 255)
_PRED_CENTER = (255, 0, 0)


class Palette:
    """配色：能进 ui.yaml 的读 ui.yaml，进不去的硬编码。"""

    def __init__(self, ui_colors):
        rgb = lambda values: tuple(int(v) for v in values)
        self.white = (255, 255, 255)
        self.robot_alive = rgb(ui_colors.robot_alive)
        self.robot_dead = rgb(ui_colors.robot_dead)
        self.armor = rgb(ui_colors.armor)
        self.observation = rgb(ui_colors.observation)
        self.prediction = rgb(ui_colors.prediction)
        self.bullet = rgb(ui_colors.bullet)
        self.hit = rgb(ui_colors.hit)
        self.camera = rgb(ui_colors.camera)
        self.rune_activatable = rgb(ui_colors.rune_activatable)
        self.rune_activated = rgb(ui_colors.rune_activated)
        self.camera_other = _EXTRA_CAMERA_VIOLET
        self.pred_center = _PRED_CENTER


class Resources:
    def __init__(self, ui_colors):
        self.c = Palette(ui_colors)
        self._fonts = {}

    def info_font(self, size):
        font = self._fonts.get(size)
        if font is None:
            font = load_cjk_font(size)
            self._fonts[size] = font
        return font


def load_cjk_font(size):
    """挑一个能画出中文的字体。

    查找顺序：PLUGYOURRM_FONT 环境变量 -> 仓库 assets/fonts -> 已知绝对路径
    -> 系统字体名（可能很慢）。都没有就退回默认字体并告警一次。
    """
    global _cjk_path_checked, _cjk_path, _warned_no_font

    if not pg.font.get_init():
        pg.font.init()

    # 字体查找只做一次：它可能要遍历十几个路径 + 逐个试建 Font 对象，
    # 每帧都做会明显拖慢渲染。查完缓存路径，之后只按字号建实例。
    if not _cjk_path_checked:
        _cjk_path = _find_cjk_font_path()
        _cjk_path_checked = True

    if _cjk_path:
        try:
            return pg.font.Font(_cjk_path, size)
        except Exception:
            # 文件在但加载失败（权限/损坏）——退回默认字体，下面给一次告警
            pass

    if not _warned_no_font:
        _warned_no_font = True
        print("[resources] 没找到能显示中文的字体，界面中文会变成方块。\n"
              "  WSL：把一份中文字体拷到 Linux 本地盘（不要放 /mnt/c，9p 读大字体文件会卡死）：\n"
              "    mkdir -p ~/.local/share/fonts/plugyourrm && \\\n"
              "    cp /mnt/c/Windows/Fonts/simhei.ttf ~/.local/share/fonts/plugyourrm/\n"
              "  Linux：sudo apt install fonts-noto-cjk\n"
              "  或设置环境变量 PLUGYOURRM_FONT=/path/to/font.ttf",
              file=sys.stderr)
    return pg.font.Font(None, size)


def _find_cjk_font_path():
    """返回第一个真正带有中文字形的字体文件；找不到返回 None。

    先按路径找、最后才按名字找，原因是名字查找走 pygame 的系统字体枚举：
    它会 fork 一个 `fc-list` 子进程。WSL 里这个调用经常超时，
    结果是"系统明明有字体，却一个都匹配不到"——表现就是全屏方块。
    """
    for path in _cjk_file_candidates():
        if _cjk_capable(path):
            return path
    # 兜底：Windows 原生 / 常规 Linux 桌面环境下这条路是好的
    for name in _CJK_FONT_CANDIDATES:
        path = pg.font.match_font(name)
        if path and _cjk_capable(path):
            return path
    return None


def _cjk_file_candidates():
    """按优先级给出候选字体文件路径。

    顺序 = 用户显式指定 > 仓库自带 > 用户本机目录 > 系统常见位置。
    仓库自带排第二，是为了让"拷进 assets/fonts 就能用"这个承诺成立；
    本机目录排在 /mnt/c 之前、且 WSL 里**直接不给** /mnt/c 候选，见 _CJK_FONT_PATHS。
    """
    env = os.environ.get("PLUGYOURRM_FONT")
    if env:
        yield env
    if _assets_fonts.is_dir():
        for path in sorted(_assets_fonts.iterdir()):
            if path.suffix.lower() in _FONT_SUFFIXES:
                yield str(path)
    for directory in _LOCAL_FONT_DIRS:
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix.lower() in _FONT_SUFFIXES:
                    yield str(path)
    in_wsl = _running_in_wsl()
    for path in _CJK_FONT_PATHS:
        if in_wsl and path.startswith("/mnt/c/"):
            continue          # 9p 上读字体会卡死，WSL 里一律不碰
        yield path


def _running_in_wsl() -> bool:
    """是不是 WSL？决定要不要冒险读 /mnt/c 上的字体。

    为什么要问这个：/mnt/c 走 9p 文件系统，读一个 19 MB 的 msyh.ttc 会卡在
    p9_client_rpc 上（内核 D 状态，信号都打断不了），表现为
    "程序启动了但界面永远不出来"，而且不给任何报错——极难排查。
    所以 WSL 里宁可退回默认字体（中文变方块，控制台有明确提示），也不去碰它。
    """
    try:
        with open("/proc/version", "r", encoding="utf-8", errors="ignore") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def _cjk_capable(path, size=24):
    """这个字体文件真的能画出"中"字吗？

    两道关，缺一不可：
      1. metrics("中") 不为 None —— 字形存在。缺字形时 pygame 用 .notdef 顶上，
         画出来就是一个空心方块；
      2. 宽度够宽 —— 个别字体会把汉字排得极窄，看着像被压扁。
    只看第 2 条会把"方块字体"误判成可用（方块宽度恰好接近一个字宽），所以两条都查。
    """
    if not os.path.exists(path):
        return False
    try:
        font = pg.font.Font(path, size)
    except Exception:
        return False
    try:
        metrics = font.metrics("中")
    except Exception:
        return False
    if not metrics or metrics[0] is None:
        return False
    return font.size("中")[0] >= size * 0.55