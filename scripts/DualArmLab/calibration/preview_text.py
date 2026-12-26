"""Pixel-sized Tk text for the camera preview, including Linux Tk builds without Xft."""

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tkinter as tk

    from PIL import ImageFont, ImageTk


def preview_size(width: int, height: int) -> tuple[int, int]:
    """Largest whole-pixel 4:3 image that fits in the available space."""
    unit = max(1, min(width // 4, height // 3))
    return 4 * unit, 3 * unit


def _lines(text: str, face: "ImageFont.FreeTypeFont", width: int) -> list[str]:
    """Tk ignores wraplength when showing a bitmap. Fit CJK text without relying on spaces."""
    lines = []
    for line in text.split("\n"):
        while width > 0 and face.getlength(line) > width:
            lo, hi = 1, len(line)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if face.getlength(line[:mid]) <= width:
                    lo = mid
                else:
                    hi = mid - 1
            lines.append(line[:lo])
            line = line[lo:].lstrip()
        lines.append(line)
    return lines


@lru_cache(maxsize=32)
def _cjk_font(pixels: int, bold: bool) -> "ImageFont.FreeTypeFont | None":
    try:
        from PIL import ImageFont
    except ImportError:
        return None

    weight = "Bold" if bold else "Regular"
    for name, index in (
        (f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", 2),  # Simplified Chinese
        ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
        ("NotoSansCJK-Regular.ttc", 2),
        ("msyh.ttc", 0),
    ):
        try:
            return ImageFont.truetype(name, pixels, index=index)
        except OSError:
            continue
    return None


class PreviewText:
    """Keep real Tk labels/buttons and their text while rendering missing glyphs through FreeType."""

    def __init__(self, win: "tk.Misc", pixels: int):
        from tkinter import font

        families = set(font.families(win))
        preferred = ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "WenQuanYi Micro Hei")
        self.family = next((f for f in preferred if f in families), None)
        self.pixels = pixels
        self.styles: dict[tk.Label | tk.Button, tuple[int, bool]] = {}
        self._photos: dict[tk.Label | tk.Button, ImageTk.PhotoImage] = {}

    def style(self, widget: "tk.Label | tk.Button", size: int, bold: bool) -> None:
        self.styles[widget] = (size, bold)
        self._draw(widget)

    def resize(self, pixels: int) -> None:
        if pixels != self.pixels:
            self.pixels = pixels
            for widget in self.styles:
                self._draw(widget)

    def set(self, widget: "tk.Label | tk.Button", text: str, fg: str | None = None) -> None:
        color = fg or widget.cget("fg")
        if widget.cget("text") != text or widget.cget("fg") != color:
            widget.configure(text=text, fg=color)
            self._draw(widget)

    def wrap(self, widget: "tk.Label", width: int) -> None:
        if widget.winfo_pixels(widget.cget("wraplength")) != width:
            widget.configure(wraplength=width)
            self._draw(widget)

    def _draw(self, widget: "tk.Label | tk.Button") -> None:
        size, bold = self.styles[widget]
        px = round(self.pixels * size / 11)
        face = None if self.family else _cjk_font(px, bold)
        if face is None:
            # A negative Tk size means pixels, independent of the display's point scaling.
            widget.configure(font=(self.family or "Noto Sans CJK SC", -px, "bold" if bold else "normal"))
            return

        from PIL import Image, ImageDraw, ImageTk

        lines = _lines(widget.cget("text"), face, widget.winfo_pixels(widget.cget("wraplength")) - 4)
        width = round(max(face.getlength(line) for line in lines)) + 4
        height = round(px * 1.4)
        image = Image.new("RGBA", (width, height * len(lines)))
        draw = ImageDraw.Draw(image)
        for i, line in enumerate(lines):
            draw.text((2, i * height + round(px * 1.06)), line, widget.cget("fg"), face, anchor="ls")
        self._photos[widget] = ImageTk.PhotoImage(image, master=widget)
        widget.configure(image=self._photos[widget])
