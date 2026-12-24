"""Explicit Windows desktop operations. Importing this module never moves/clicks."""

from __future__ import annotations

import ctypes
import os
from dataclasses import asdict, dataclass
from typing import Any, Mapping


class WindowError(RuntimeError):
    """A desktop operation could not be verified against its chosen window."""


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.left + self.width, self.top + self.height

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WindowInfo":
        return cls(int(data["hwnd"]), str(data["title"]), int(data["left"]), int(data["top"]), int(data["width"]), int(data["height"]))


def enable_dpi_awareness() -> None:
    """Call before creating the UI; make capture and input physical-pixel based."""
    if os.name != "nt":
        return
    try:
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            # PER_MONITOR_AWARE_V2. An already configured host may reject a reset.
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
        shcore = ctypes.windll.shcore
        shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def _win32():
    if os.name != "nt":
        raise WindowError("Live desktop capture and input require Windows")
    try:
        import win32api
        import win32con
        import win32gui
    except ImportError as exc:
        raise WindowError("Install pywin32 for Windows capture/window control") from exc
    return win32gui, win32con, win32api


def get_window(hwnd: int) -> WindowInfo:
    gui, _, _ = _win32()
    try:
        if not gui.IsWindow(hwnd) or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd):
            raise WindowError("The selected window is missing, hidden, or minimized")
        left, top = gui.ClientToScreen(hwnd, (0, 0))
        _, _, width, height = gui.GetClientRect(hwnd)
        if width <= 0 or height <= 0:
            raise WindowError("The selected window has an empty client area")
        return WindowInfo(int(hwnd), gui.GetWindowText(hwnd), int(left), int(top), int(width), int(height))
    except WindowError:
        raise
    except Exception as exc:
        raise WindowError(f"Cannot inspect the selected window: {exc}") from exc


def list_windows() -> list[WindowInfo]:
    gui, _, _ = _win32()
    result: list[WindowInfo] = []

    def collect(hwnd, _context):
        try:
            info = get_window(hwnd)
            if info.title.strip():
                result.append(info)
        except WindowError:
            pass
        return True

    gui.EnumWindows(collect, None)
    return sorted(result, key=lambda item: (item.title.casefold(), item.hwnd))


def _same_geometry(first: WindowInfo, second: WindowInfo) -> bool:
    return (first.hwnd, first.left, first.top, first.width, first.height) == (second.hwnd, second.left, second.top, second.width, second.height)


def capture_window(hwnd: int):
    """Read the visible desktop, including occluders; never use hidden PrintWindow."""
    from PIL import ImageGrab

    before = get_window(hwnd)
    try:
        image = ImageGrab.grab(bbox=before.bounds, all_screens=True).convert("RGB")
    except Exception as exc:
        raise WindowError(f"Cannot capture the selected client area: {exc}") from exc
    after = get_window(hwnd)
    if not _same_geometry(before, after) or image.size != (before.width, before.height):
        raise WindowError("Window geometry changed during capture; recalibrate")
    return image


def place_window(hwnd: int, left: int, top: int, width: int, height: int) -> WindowInfo:
    """Explicitly place client bounds without activating the selected window."""
    if width <= 0 or height <= 0:
        raise WindowError("Window client dimensions must be positive")
    gui, con, _ = _win32()
    before = get_window(hwnd)
    try:
        outer_left, outer_top, outer_right, outer_bottom = gui.GetWindowRect(hwnd)
        x_offset, y_offset = before.left - outer_left, before.top - outer_top
        frame_width = outer_right - outer_left - before.width
        frame_height = outer_bottom - outer_top - before.height
        gui.SetWindowPos(hwnd, 0, int(left - x_offset), int(top - y_offset), int(width + frame_width), int(height + frame_height), con.SWP_NOZORDER | con.SWP_NOACTIVATE)
        return get_window(hwnd)
    except WindowError:
        raise
    except Exception as exc:
        raise WindowError(f"Cannot place the selected window: {exc}") from exc


def focus_window(hwnd: int) -> None:
    """Activate only when the caller explicitly requests automated execution."""
    gui, con, _ = _win32()
    try:
        if not gui.IsWindow(hwnd):
            raise WindowError("The selected window no longer exists")
        if gui.IsIconic(hwnd):
            gui.ShowWindow(hwnd, con.SW_RESTORE)
        gui.SetForegroundWindow(hwnd)
    except WindowError:
        raise
    except Exception as exc:
        raise WindowError(f"Cannot focus the selected window: {exc}") from exc


def assert_clickable(hwnd: int, x: int, y: int, expected: WindowInfo) -> None:
    """Fail closed before *each* click if pixels no longer belong to this window."""
    gui, _, _ = _win32()
    current = get_window(hwnd)
    if expected.hwnd != hwnd or not _same_geometry(current, expected):
        raise WindowError("Window geometry changed; pause and recalibrate before clicking")
    if not current.left <= x < current.left + current.width or not current.top <= y < current.top + current.height:
        raise WindowError("Click target is outside the selected physical client bounds")
    try:
        root = gui.GetAncestor(hwnd, 2)  # GA_ROOT
        foreground = gui.GetForegroundWindow()
        if not foreground or gui.GetAncestor(foreground, 2) != root:
            raise WindowError("The selected window is not in the foreground")
        under_point = gui.WindowFromPoint((int(x), int(y)))
        if not under_point or gui.GetAncestor(under_point, 2) != root:
            raise WindowError("The click target is obscured by another window")
    except WindowError:
        raise
    except Exception as exc:
        raise WindowError(f"Cannot verify the click target: {exc}") from exc


def click_point(x: int, y: int) -> None:
    """Send exactly one left click. Caller must perform assert_clickable first."""
    _, con, api = _win32()
    try:
        api.SetCursorPos((int(x), int(y)))
        api.mouse_event(con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        api.mouse_event(con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    except Exception as exc:
        raise WindowError(f"Cannot send the requested click: {exc}") from exc
