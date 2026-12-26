"""Local display requests. Only a user-provided image path may be opened."""

import io
from pathlib import Path
import re

from PIL import Image, ImageOps

_PREVIEW = re.compile(
    r"^(?:(?:take|capture|grab|save|show|display|preview)(?: me)? (?:an? |the |my )?"
    r"(?:screen ?shot|screen capture|snapshot|(?:picture|photo|image) of (?:my |the )?screen)"
    r"(?:,? (?:and |then )?(?:show|display|preview)(?: it)?(?: to me| me)?(?: on (?:the |my )?screen)?)?"
    r"|(?:show|display|preview)(?: me)? (?:my |the )?(?:current )?screen)[.!?]*$",
    re.I,
)
_IMAGE = re.compile(
    r"""^(?:show|display|preview)(?: me)? (?:(?:the |my )?(?:image|photo|picture) )?["'“]?"""
    r"""(.+?\.(?:png|jpg|jpeg|webp))["'”]?(?: on (?:my |the )?screen)?[.!?]*$""",
    re.I,
)
_BIG = re.compile(
    r"^(?:show|display|put|print|write)(?: me)?(?: the (?:words?|text|message|letters?))?[, :]+"
    r"(.+?)\s+(?:on (?:my |the )?screen|in (?:big|large|huge|giant)(?: (?:font|letters|text|print)){0,2})"
    r"(?: (?:on (?:my |the )?screen|in (?:big|large|huge)(?: (?:font|letters|text|print)){0,2}))?[.!?]*$",
    re.I,
)
BIG_REQUEST = re.compile(
    r"\b(?:show|display|print|put|write|project)\b.*\b(?:(?:big|large|huge|giant) (?:letters|font|text|print)|on (?:my |the )?screen)\b",
    re.I,
)


def display_request(text: str) -> tuple[str, str] | None:
    if _PREVIEW.fullmatch(text):
        return "capture", "save" if re.search(
            r"\b(?:save|take|capture|grab)\b", text, re.I
        ) else ""
    if match := _IMAGE.fullmatch(text):
        return "picture", match[1]
    if match := re.fullmatch(
        r'(?:show|display|print)(?: me)?(?: the (?:words?|text|message))?[:, ]+["“](.+)["”][.!?]*',
        text,
        re.I,
    ):
        return "text", match[1]
    if match := _BIG.fullmatch(text):
        value = match[1].strip()
        if value[:1] in ('"', "'", "“", "‘") and value[-1:] in ('"', "'", "”", "’"):
            return "text", value[1:-1]
        # A content request needs a model answer, never a verbatim echo.
        if not re.search(
            r"\b(?:this|that|these|my|it|answer|result|solution|steps|the|a|an|picture|photo|image|"
            r"what|why|how|where|when|who|is|solve|calculate|explain|screenshot)\b|[=+*/?]",
            value,
            re.I,
        ):
            return "text", value
    return None


def read_image(name: str) -> bytes:
    path = Path(name).expanduser()
    if not path.is_absolute():
        if path.name != name:
            raise ValueError("Use an absolute path")
        path = Path.home() / "Pictures" / name
    if not path.is_file() or path.stat().st_size > 24 * 1024 * 1024:
        raise ValueError("Image unavailable")
    with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as src:
        if src.width * src.height > 32_000_000:
            raise ValueError("Image too large")
        src.thumbnail((1920, 1200))
        preview = ImageOps.exif_transpose(src).convert("RGBA")
        data = io.BytesIO()
        preview.save(data, format="PNG")
        return data.getvalue()
