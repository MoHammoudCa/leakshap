"""The window's look.

With sv-ttk installed (it comes with `pip install "leakdeflator[gui]"`) the window uses the Sun Valley
theme. Without it the window opens in a built-in theme with the same colours. Both looks define the same
style names, so the layout code never asks which one is in use.
"""
from __future__ import annotations

import sys
from tkinter import font as tkfont
from tkinter import ttk

BACKGROUND = "#fafafa"
BORDER = "#e0e0e0"
TEXT = "#1b1b1b"
HINT = "#5f5f5f"
ACCENT = "#005fb8"
ACCENT_PRESSED = "#00467f"
ACCENT_SOFT = "#e3eef9"       # a finished step
FOUND_FILL, FOUND_TEXT = "#fde7e9", "#8f1f14"
CLEAN_FILL, CLEAN_TEXT = "#dff6dd", "#0f6b0f"
NOTE_FILL, NOTE_TEXT = "#fff8e6", "#6b4500"

# The first family the computer has is used. The theme's own choice, Segoe UI Variable, exists on
# Windows 11 only; anywhere else Tk would fall back to a default that is hard to read.
FAMILIES = {
    "win32": ["Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI"],
    "darwin": [".AppleSystemUIFont", "SF Pro Text", "Helvetica Neue", "Helvetica"],
    "linux": ["Inter", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
}
# name: (size in pixels, weight). Sizes are negative for Tk, which then reads them as pixels.
FONTS = {"LDCaption": (12, "normal"), "LDBody": (14, "normal"), "LDStrong": (14, "bold"),
         "LDHead": (16, "bold"), "LDTitle": (20, "bold"), "LDNumber": (28, "bold")}
SUN_VALLEY_FONTS = ("SunValleyCaptionFont", "SunValleyBodyFont", "SunValleyBodyStrongFont",
                    "SunValleyBodyLargeFont", "SunValleySubtitleFont", "SunValleyTitleFont",
                    "SunValleyTitleLargeFont", "SunValleyDisplayFont")


def has_sun_valley() -> bool:
    try:
        import sv_ttk  # noqa: F401
    except ImportError:
        return False
    return True


def pick_family(candidates, available) -> str | None:
    """The first of `candidates` that is among `available`, spelled as the computer spells it.

    Tk ignores the case of a family name, and some systems list every family in lower case.
    """
    spelled = {name.lower(): name for name in available}
    return next((spelled[name.lower()] for name in candidates if name.lower() in spelled), None)


def font_family(root) -> str:
    """The family the window's text uses on this computer."""
    platform = sys.platform if sys.platform in FAMILIES else "linux"
    found = pick_family(FAMILIES[platform], set(tkfont.families(root)))
    return found or tkfont.nametofont("TkDefaultFont", root=root).actual("family")


def _make_fonts(root, family: str) -> None:
    """Our named fonts. Made through Tk itself: a `tkfont.Font` object deletes its font when it is collected."""
    existing = set(tkfont.names(root))
    for name, (size, weight) in FONTS.items():
        action = "configure" if name in existing else "create"
        root.tk.call("font", action, name, "-family", family, "-size", -size, "-weight", weight)


def _plain(root, style: ttk.Style) -> None:
    """A built-in theme dressed in the same colours, for a computer without sv-ttk."""
    style.theme_use("clam" if "clam" in style.theme_names() else style.theme_use())
    root.configure(background=BACKGROUND)
    style.configure(".", background=BACKGROUND, foreground=TEXT, font="LDBody", bordercolor=BORDER,
                    lightcolor=BACKGROUND, darkcolor=BACKGROUND, troughcolor="#ececec", focuscolor=ACCENT)
    style.configure("TEntry", fieldbackground="#ffffff", padding=4)
    style.configure("TCombobox", fieldbackground="#ffffff", padding=4)
    style.map("TCombobox", fieldbackground=[("readonly", "#ffffff"), ("disabled", "#f0f0f0")])
    style.configure("TSpinbox", fieldbackground="#ffffff", padding=4)
    style.configure("TButton", background="#fdfdfd", padding=(10, 5))
    style.map("TButton", background=[("active", "#f2f2f2"), ("disabled", "#f4f4f4")],
              foreground=[("disabled", "#9a9a9a")])
    style.configure("Card.TFrame", background=BACKGROUND, relief="solid", borderwidth=1, bordercolor=BORDER)
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT,
                    padding=(14, 6), font="LDStrong")
    style.map("Accent.TButton", background=[("disabled", "#9ab8d6"), ("pressed", ACCENT_PRESSED), ("active", "#0a6cc9")],
              foreground=[("disabled", "#ffffff")])
    style.configure("Toggle.TButton", background="#fdfdfd", padding=(12, 5))
    style.map("Toggle.TButton", background=[("selected", ACCENT), ("active", "#f2f2f2")],
              foreground=[("selected", "#ffffff")])
    style.configure("Treeview", fieldbackground="#ffffff", background="#ffffff")
    style.configure("Treeview.Heading", font="LDStrong", background="#f3f3f3")


def _our_styles(style: ttk.Style) -> None:
    """Styles of our own, the same in both looks."""
    style.configure("Head.TLabel", font="LDHead")
    style.configure("Title.TLabel", font="LDTitle")
    style.configure("Big.TLabel", font="LDHead")
    style.configure("Number.TLabel", font="LDNumber")
    style.configure("Field.TLabel", font="LDStrong")
    style.configure("Hint.TLabel", font="LDCaption", foreground=HINT)
    style.configure("Found.TLabel", font="LDCaption", foreground=FOUND_TEXT, background=FOUND_FILL, padding=(8, 2))
    style.configure("Clean.TLabel", font="LDCaption", foreground=CLEAN_TEXT, background=CLEAN_FILL, padding=(8, 2))
    style.configure("Note.TLabel", foreground=NOTE_TEXT, background=NOTE_FILL, padding=(10, 6))
    linespace = tkfont.nametofont("LDBody", root=style.master).metrics("linespace")
    style.configure("Treeview", rowheight=max(26, linespace + 10))


def apply(root) -> str:
    """Give the window its look. Returns "sun-valley" or "plain"."""
    family = font_family(root)
    _make_fonts(root, family)
    style = ttk.Style(root)
    if has_sun_valley():
        import sv_ttk

        sv_ttk.set_theme("light", root)
        for name in SUN_VALLEY_FONTS:
            font = tkfont.nametofont(name, root=root)
            weight = "bold" if "Semibold" in font.cget("family") or font.cget("weight") == "bold" else "normal"
            font.configure(family=family, weight=weight)
        look = "sun-valley"
    else:
        _plain(root, style)
        look = "plain"
    _our_styles(style)
    return look
