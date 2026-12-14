"""Which picture files CNNbuddy can read, and what it says when it cannot.

Kept separate (and free of Pillow imports at module level) so the extension
rules can be unit-tested on a machine that has no image libraries installed.

Three honest facts this module encodes:
* JPG / PNG / BMP / WEBP / TIFF / GIF are read by Pillow itself — no extras.
* HEIC (iPhone photos) needs the optional ``pillow-heif`` package. When it is
  missing, CNNbuddy says so by name instead of reporting "unreadable file".
* Animated GIFs and multi-page TIFFs are read as their FIRST frame only. A
  model that watches video is not what this is.
"""
from __future__ import annotations

import os
from typing import Any, Optional

# Read by Pillow out of the box.
BASE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif")
MAX_SAFE_IMAGE_PIXELS = 40_000_000
# Need the optional pillow-heif plugin (installed by install.sh / requirements.txt).
HEIC_EXTS = (".heic", ".heif")

# Formats that only look like pictures but are not supported at all. Saying this
# out loud beats a generic "could not read this picture".
NOT_PICTURES = {
    ".xlsx": "Excel workbooks (.xlsx) are not pictures — upload them as a spreadsheet instead (CNNbuddy reads the first sheet).",
    ".xls": "Old Excel files (.xls) are not pictures. Save the sheet as .csv and train a spreadsheet model instead.",
    ".pdf": "PDFs are not pictures here. Save the page as .png or .jpg, or use My Agent for document questions.",
    ".svg": "SVG is vector art, which this reader cannot open. Export it as .png first.",
    ".mp4": "Video is not supported — only still pictures. Save one frame as .png or .jpg.",
    ".mov": "Video is not supported — only still pictures. Save one frame as .png or .jpg.",
    ".avi": "Video is not supported — only still pictures. Save one frame as .png or .jpg.",
    ".mp3": "Audio is not supported — CNNbuddy trains on pictures and spreadsheets.",
    ".wav": "Audio is not supported — CNNbuddy trains on pictures and spreadsheets.",
}

_heif_state: Optional[bool] = None


class ImagePixelLimitError(ValueError):
    """Raised before decoding an image whose dimensions exceed a caller's cap."""


def register_heif() -> bool:
    """Teach Pillow to read HEIC, if the optional plugin is installed.

    Safe to call repeatedly: the answer is cached, and a missing or broken
    plugin is reported as ``False`` rather than raising.
    """
    global _heif_state
    if _heif_state is None:
        try:
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
            _heif_state = True
        except Exception:
            _heif_state = False
    return _heif_state


def heic_available() -> bool:
    """True when .heic/.heif files can actually be opened on this machine."""
    return register_heif()


def accepted_extensions() -> tuple[str, ...]:
    """Every extension CNNbuddy will accept right now (HEIC only if readable)."""
    return BASE_EXTS + HEIC_EXTS if heic_available() else BASE_EXTS


def is_accepted(name: str) -> bool:
    return str(name or "").lower().endswith(accepted_extensions())


def looks_like_heic(name: str) -> bool:
    return str(name or "").lower().endswith(HEIC_EXTS)


def refusal_for(name: str) -> str:
    """Plain-English reason a file was not accepted, or "" if it was."""
    lowered = str(name or "").lower()
    ext = os.path.splitext(lowered)[1]
    if ext in BASE_EXTS:
        return ""
    if ext in HEIC_EXTS:
        if register_heif():
            return ""
        return ("iPhone photos (.heic) need the free pillow-heif plugin, which is not installed here. "
                "Run install.sh again (or: pip install pillow-heif), then restart CNNbuddy — "
                "or export the picture as .jpg.")
    if ext in NOT_PICTURES:
        return NOT_PICTURES[ext]
    if ext:
        return f"'{ext}' is not a picture format CNNbuddy reads. Use one of: {', '.join(BASE_EXTS)} (plus .heic when the plugin is installed)."
    return "That file has no extension, so CNNbuddy cannot tell whether it is a picture."


def format_note() -> str:
    """One-line summary for the UI and the Guide — always matches reality."""
    base = "JPG, PNG, BMP, WEBP, TIFF and GIF"
    if register_heif():
        return f"{base} and HEIC (iPhone). Animated GIFs and multi-page TIFFs are read as their first frame only."
    return (f"{base}. HEIC (iPhone) needs the free pillow-heif plugin — install it and restart to add it. "
            "Animated GIFs and multi-page TIFFs are read as their first frame only.")


def open_image(source: Any, *, max_pixels: int | None = None) -> Any:
    """Open a picture from a path or bytes — first frame, HEIC included if possible.

    When ``max_pixels`` is set, dimensions are checked before ``load()`` can
    allocate the decoded pixel buffer. Raises whatever Pillow raises for a
    genuinely broken file; callers already turn that into an honest message.
    """
    from PIL import Image

    register_heif()
    image = Image.open(source)
    try:
        if max_pixels is not None:
            width, height = image.size
            if width < 1 or height < 1 or width * height > max_pixels:
                raise ImagePixelLimitError(
                    f"Image exceeds the configured {max_pixels:,}-pixel limit."
                )
        # Animated GIF / multi-page TIFF: use the first frame, deterministically.
        if getattr(image, "is_animated", False):
            image.seek(0)
        image.load()
        return image
    except Exception:
        image.close()
        raise
