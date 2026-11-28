"""EXPERIMENTAL — let the CNN see and control a real desktop app/game.

This is the Phase 2 hook for "give it access to a desktop app or game".
It is intentionally DISABLED unless the environment variable
    CNNbuddy_ALLOW_DESKTOP=1
is set AND the optional dependencies are installed AND a real display exists.

CNNbuddy never ships screenshots anywhere — capture happens locally in memory.
Nothing here is enabled by default.
"""
import os
import sys

ALLOW = os.environ.get("CNNbuddy_ALLOW_DESKTOP") == "1"


def _has_display() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return True  # Windows / macOS sessions have a display by definition
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def probe() -> dict:
    """Return what desktop access would be possible on this machine (no side effects)."""
    out = {
        "enabled": ALLOW,
        "display": _has_display(),
        "mss": _has("mss"),
        "pyautogui": _has("pyautogui"),
        "pillow": _has("PIL"),
    }
    reasons = []
    if not ALLOW:
        reasons.append("set CNNbuddy_ALLOW_DESKTOP=1 to enable (off by default)")
    if not out["mss"]:
        reasons.append("pip install mss (window capture)")
    if not out["pyautogui"]:
        reasons.append("pip install pyautogui (keyboard/mouse control)")
    if not out["display"]:
        reasons.append("no display detected — this build runs headless")
    out["ready"] = ALLOW and out["mss"] and out["pyautogui"] and out["display"]
    out["reasons"] = reasons
    return out


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False

