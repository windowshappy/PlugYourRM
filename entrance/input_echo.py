# entrance/input_echo.py
"""把"键盘到底有没有进来"直接画在屏幕上。

这个项目踩得最久的一个坑就是"窗口出来了，但按键没反应"。它有三种完全不同的原因，
而在终端里一点区别都看不出来：

  ① 窗口没拿到键盘焦点 —— 最常见。WSLg 的窗口有时是"看着在前面，其实焦点还在终端"，
     用鼠标在窗口里点一下就好。
  ② Windows 中文输入法把按键吃掉了 —— 输入法在组词状态下会截走按键，
     切到英文（Shift / Win+Space）就好。
  ③ 程序自己没处理这个键 —— 那才是代码问题。

所以这里做一个两行的回显，用户瞟一眼就能判断属于哪一种：

    · 焦点没了  -> 屏幕顶部弹一条警告横幅
    · 每收一个键 -> 左下角更新"最近按键 / 已收数量"

回显只在几种异常下才重要，但一直画着成本极低（一帧一个 text 渲染，且做了缓存），
对教学平台来说反而是一个"看得见输入链路"的教具。
"""
from __future__ import annotations

import time

import pygame as pg

from sim.render.resources import load_cjk_font

# 颜色：和游戏内 HUD 的暗色调保持一致，不抢注意力
_DIM = (120, 126, 138)
_WARN_BG = (92, 62, 12)
_WARN_FG = (255, 214, 120)
_HINT_BG = (24, 30, 26)
_HINT_FG = (150, 220, 160)


class InputEcho:
    """记录焦点与最近按键，并把结果画在屏幕角落。"""

    def __init__(self) -> None:
        self._font = load_cjk_font(15)
        self._warn_font = load_cjk_font(20)
        self.last_key = ""
        self.last_at = 0.0
        self.count = 0
        self.focused = True
        # 文本缓存：同样的内容不重复 render（每帧 render 一次也不贵，
        # 但按键连按时会白白创建几十张 surface）。
        self._cache_key = None
        self._cache_surface = None

    # ------------------------------------------------------------ 采集
    def note(self, event) -> None:
        """喂进一个事件。KEYDOWN 时更新"最近按键"。"""
        if event.type == pg.KEYDOWN:
            self.last_key = pg.key.name(event.key)
            self.last_at = time.time()
            self.count += 1

    def poll_focus(self) -> bool:
        """每帧问一次窗口焦点。SDL 的 get_focused 比事件更实时（不需要先有按键）。"""
        self.focused = bool(pg.key.get_focused())
        return self.focused

    # ------------------------------------------------------------ 绘制
    def draw(self, screen: pg.Surface, hint: str | None = None) -> None:
        """在屏幕底部画输入回显；没焦点时额外在顶部画警告横幅。

        hint: 额外的一句提示（比如游戏里还没造车时提示 F1–F6），没有就不画。
        """
        self.poll_focus()
        w, h = screen.get_size()

        # ---- 顶部：失焦警告
        if not self.focused:
            self._banner(screen, "窗口没有键盘焦点 —— 用鼠标点一下窗口，按键才会进来",
                         _WARN_BG, _WARN_FG, w, h, top=True)

        # ---- 底部：输入回显（最近按键 2 秒内高亮，久了变暗）
        fresh = (time.time() - self.last_at) < 2.0
        key_text = self.last_key if self.last_key else "—"
        line = f"输入  焦点:{'有' if self.focused else '无'}   最近按键:{key_text}   已收:{self.count}"
        color = (220, 230, 240) if fresh else _DIM
        surf = self._text(line, color)
        pad = 6
        bg = pg.Surface((surf.get_width() + pad * 2, surf.get_height() + pad * 2), pg.SRCALPHA)
        bg.fill((0, 0, 0, 120))
        x, y = 10, h - bg.get_height() - 10
        screen.blit(bg, (x, y))
        screen.blit(surf, (x + pad, y + pad))

        # ---- 额外提示（造车 / 操作说明之类）
        if hint:
            self._banner(screen, hint, _HINT_BG, _HINT_FG, w, h, top=False)

    # ------------------------------------------------------------ 内部
    def _text(self, text: str, color) -> pg.Surface:
        key = (text, color)
        if key != self._cache_key:
            self._cache_surface = self._font.render(text, True, color)
            self._cache_key = key
        return self._cache_surface

    def _banner(self, screen, text, bg_color, fg_color, w, h, top: bool) -> None:
        surf = self._warn_font.render(text, True, fg_color)
        pad_x, pad_y = 18, 10
        rect = pg.Rect(0, 0, surf.get_width() + pad_x * 2, surf.get_height() + pad_y * 2)
        rect.centerx = w // 2
        rect.y = 14 if top else h - rect.height - 46
        layer = pg.Surface(rect.size, pg.SRCALPHA)
        layer.fill((*bg_color, 235))
        screen.blit(layer, rect.topleft)
        screen.blit(surf, (rect.x + pad_x, rect.y + pad_y))
