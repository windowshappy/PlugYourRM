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
_CJK_FONT_PATHS = (
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
)

_FONT_SUFFIXES = (".ttf", ".ttc", ".otf")
_assets_fonts = Path(__file__).resolve().parents[2] / "assets" / "fonts"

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
              "  WSL：确认 /mnt/c/Windows/Fonts/msyh.ttc 可读\n"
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

    顺序 = 用户显式指定 > 仓库自带 > 系统常见位置。
    仓库自带排第二，是为了让"拷进 assets/fonts 就能用"这个承诺成立。
    """
    env = os.environ.get("PLUGYOURRM_FONT")
    if env:
        yield env
    if _assets_fonts.is_dir():
        for path in sorted(_assets_fonts.iterdir()):
            if path.suffix.lower() in _FONT_SUFFIXES:
                yield str(path)
    yield from _CJK_FONT_PATHS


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