"""Layout boxes: rectangles that say what goes where in a picture.

Flux 3 Klein and MOSS-Image read a layout from ComfyUI's Create Bounding Boxes
node - each box has a place, a kind and a description, and a layout-prompt
node turns them into text the model was trained on. ComfyUI draws those boxes
in its own canvas; EasyAI has its own editor and hands the result over here.

Boxes are kept as fractions of the canvas (0 to 1) rather than pixels, so
they survive a change of picture or of shape. They become pixels only when a
run is put together and the canvas size is known.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace

#: What a box can hold. "character" is MOSS-Image's: an object box it is told
#: to draw as a person or creature. Flux 3 treats it as a plain object.
KINDS = ("object", "text", "character")

#: The node's own name for each kind.
_NODE_TYPE = {"object": "obj", "text": "text", "character": "obj"}


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    kind: str = "object"
    #: What the box shows, in words.
    desc: str = ""
    #: For text boxes: the exact words to render.
    text: str = ""
    #: Colour names a MOSS-Image layout gave this item, carried through
    #: unchanged so editing the boxes does not lose them.
    palette: tuple[str, ...] = field(default=())

    def clamped(self) -> "Box":
        """The same box, kept inside the canvas and at least a sliver wide."""
        x = min(max(self.x, 0.0), 0.99)
        y = min(max(self.y, 0.0), 0.99)
        w = min(max(self.w, 0.01), 1.0 - x)
        h = min(max(self.h, 0.01), 1.0 - y)
        kind = self.kind if self.kind in KINDS else "object"
        return replace(self, x=x, y=y, w=w, h=h, kind=kind)

    def to_json(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "kind": self.kind, "desc": self.desc, "text": self.text,
                "palette": list(self.palette)}

    @staticmethod
    def from_json(raw) -> "Box | None":
        if not isinstance(raw, dict):
            return None
        try:
            return Box(float(raw["x"]), float(raw["y"]), float(raw["w"]),
                       float(raw["h"]), str(raw.get("kind") or "object"),
                       str(raw.get("desc") or ""), str(raw.get("text") or ""),
                       tuple(str(c) for c in raw.get("palette") or ())).clamped()
        except (KeyError, TypeError, ValueError):
            return None


def to_editor_state(boxes: list[Box], width: int, height: int) -> list[dict]:
    """The boxes as Create Bounding Boxes stores them, in canvas pixels."""
    state = []
    for box in boxes:
        box = box.clamped()
        left, top = round(box.x * width), round(box.y * height)
        state.append({
            "x": left,
            "y": top,
            "width": max(1, min(width - left, round(box.w * width))),
            "height": max(1, min(height - top, round(box.h * height))),
            "metadata": {
                "type": _NODE_TYPE[box.kind],
                "text": box.text if box.kind == "text" else "",
                "desc": box.desc,
                "palette": [],
            },
        })
    return state


def numbers(boxes: list[Box]) -> list[int]:
    """The number each box is cited by in a prompt - ``<obj_N>``.

    Both layout nodes count every box, text boxes included, in drawing order
    from 1 (ComfyUI's comfy_extras/nodes_flux.py and nodes_moss_image.py).
    """
    return list(range(1, len(boxes) + 1))


def character_numbers(boxes: list[Box]) -> str:
    """MOSS-Image's ``character_boxes``: "1, 3" for the boxes holding characters."""
    return ", ".join(str(n) for box, n in zip(boxes, numbers(boxes))
                     if box.kind == "character")


def summary(boxes: list[Box]) -> tuple[int, int]:
    """(object boxes, text boxes), for the line under the prompt."""
    texts = sum(1 for b in boxes if b.kind == "text")
    return len(boxes) - texts, texts


# --- MOSS-Image layouts written into the prompt -------------------------------
# MOSS-Image reads its layout as JSON in the prompt itself - the same JSON
# ComfyUI's MOSS-Image Layout Prompt node writes (comfy_extras/
# nodes_moss_image.py):
#
#     {"summary": {"caption": "..."},
#      "items": [{"label": "object", "caption": "...", "bbox": [y0, x0, y1, x1]}],
#      "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
#
# Each bbox is in pixels of the generated picture, measured from its centre.
# A prompt written that way - by hand, by the prompt helper, or pasted from a
# template - can be opened in the box editor, and boxes drawn there are
# written back the same way.

_LABEL_TO_KIND = {"text": "text", "character": "character", "object": "object"}


def parse_layout(text: str) -> dict | None:
    """The MOSS layout a prompt holds, or None if it is plain words."""
    text = (text or "").strip()
    if not text.startswith("{"):
        return None
    try:
        layout = json.loads(text)
    except ValueError:
        return None
    if not isinstance(layout, dict):
        return None
    if not isinstance(layout.get("items"), list) and not isinstance(layout.get("summary"), dict):
        return None
    return layout


def layout_caption(layout: dict) -> str:
    summary = layout.get("summary")
    return str(summary.get("caption") or "") if isinstance(summary, dict) else ""


def _edges(bbox, layout: dict) -> tuple[float, float, float, float] | None:
    """(left, top, right, bottom) in pixels from the centre, whatever the order."""
    if not (isinstance(bbox, list) and len(bbox) == 4):
        return None
    try:
        a, b, c, d = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if str(layout.get("bbox_format") or "yxyx").lower() == "xyxy":
        return a, b, c, d
    return b, a, d, c


def layout_to_boxes(layout: dict, width: int, height: int) -> list[Box]:
    """The layout's items as boxes on a ``width`` x ``height`` picture.

    Anything reaching past the picture's edge - a layout written for a
    different shape - is kept inside it.
    """
    found = []
    for item in layout.get("items") or []:
        if not isinstance(item, dict):
            continue
        edges = _edges(item.get("bbox"), layout)
        if edges is None:
            continue
        left, top, right, bottom = edges
        x0 = (left + width // 2) / width
        y0 = (top + height // 2) / height
        x1 = (right + width // 2) / width
        y1 = (bottom + height // 2) / height
        x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
        y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
        palette = item.get("palette") if isinstance(item.get("palette"), list) else []
        found.append(Box(
            x0, y0, x1 - x0, y1 - y0,
            _LABEL_TO_KIND.get(str(item.get("label") or "").lower(), "object"),
            str(item.get("caption") or ""), str(item.get("text") or ""),
            tuple(str(c) for c in palette)).clamped())
    return found


def boxes_to_layout(boxes: list[Box], width: int, height: int,
                    base: dict | None = None, caption: str = "") -> dict:
    """A MOSS layout holding these boxes, on a ``width`` x ``height`` picture.

    ``base`` is the layout the prompt held before: its summary - caption,
    meta, palette, canvas - is kept as it was and only the items are
    replaced. Without one, ``caption`` becomes the summary, as the layout
    node does with a plain prompt.
    """
    layout = json.loads(json.dumps(base)) if isinstance(base, dict) else {}
    summary = layout.get("summary") if isinstance(layout.get("summary"), dict) else {}
    if not base:
        summary = {"caption": caption.strip()}
    items = []
    for box in boxes:
        box = box.clamped()
        item = {"label": box.kind, "caption": box.desc}
        if box.kind == "text":
            item["text"] = box.text
        if box.palette:
            item["palette"] = list(box.palette)
        # The node's own rounding: edges enclose the box, origin at the centre.
        item["bbox"] = [
            math.floor(round(box.y * height, 9)) - height // 2,
            math.floor(round(box.x * width, 9)) - width // 2,
            math.ceil(round((box.y + box.h) * height, 9)) - height // 2,
            math.ceil(round((box.x + box.w) * width, 9)) - width // 2,
        ]
        items.append(item)
    out = {key: value for key, value in layout.items()
           if key not in ("summary", "items", "bbox_coord_space", "bbox_format")}
    return {"summary": summary, **out, "items": items,
            "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}


def layout_text(layout: dict) -> str:
    """How the layout goes into the prompt box: one line, like the node's."""
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def rescale_layout(text: str, old: tuple[int, int], new: tuple[int, int]) -> str:
    """The same layout on a picture of another size, boxes in proportion.

    The pixels are absolute, so changing the shape or the detail after
    drawing would otherwise push every box off where it was drawn.
    """
    layout = parse_layout(text)
    if layout is None or tuple(old) == tuple(new):
        return text
    boxes = layout_to_boxes(layout, *old)
    return layout_text(boxes_to_layout(boxes, *new, base=layout))


def layout_extent(layout: dict) -> tuple[int, int]:
    """The smallest picture (width, height) the layout's boxes fit inside."""
    half_w = half_h = 0.0
    for item in layout.get("items") or []:
        edges = _edges(item.get("bbox"), layout) if isinstance(item, dict) else None
        if edges:
            left, top, right, bottom = edges
            half_w = max(half_w, abs(left), abs(right))
            half_h = max(half_h, abs(top), abs(bottom))
    return int(math.ceil(half_w * 2)), int(math.ceil(half_h * 2))


# --- MiniMax H3 Image layouts: drawn as a picture, described in words ---------
# H3 Image has no layout node. Its bbox workflow showed the model a picture
# with the boxes drawn on it - <Picture 1> - and wrote the layout out as text
# beside the prompt. EasyAI does both itself: render_layout() draws the
# picture, h3_layout_text() writes the words, and parse_h3_layout() reads the
# words back so a finished picture's boxes can be opened again.

#: The canvas colours the original H3 bbox node used, in box order.
H3_COLOURS = (
    ("red", "#e53935"), ("green", "#43a047"), ("blue", "#1e88e5"),
    ("orange", "#fb8c00"), ("purple", "#8e24aa"), ("teal", "#00897b"),
    ("pink", "#d81b60"), ("yellow", "#fdd835"), ("brown", "#6d4c41"),
    ("grey", "#757575"),
)

H3_LAYOUT_HEADER = (
    "Layout: <Picture 1> is a layout sketch. Each numbered, coloured box marks "
    "where something goes in the final picture. Follow the layout, and do not "
    "draw the boxes, their numbers or their outlines.")

_H3_LINE = re.compile(
    r"^Box (\d+) \(([a-z]+), [^;]*; x (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)%, "
    r"y (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)%\)(?: \[(text|character)\])?: ?(.*)$")


def h3_colour(index: int) -> tuple[str, str]:
    """(name, hex) for the box at ``index`` (0-based)."""
    return H3_COLOURS[index % len(H3_COLOURS)]


def _place_words(box: Box) -> str:
    """Where a box sits, in words: "left, middle", "top right", "centre"."""
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    across = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    down = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    if (across, down) == ("centre", "middle"):
        where = "centre"
    else:
        where = f"{down} {across}" if across != "centre" else f"{down} centre"
    size = box.w * box.h
    scale = "large" if size > 0.25 else "small" if size < 0.04 else "medium"
    shape = "tall" if box.h > box.w * 1.6 else "wide" if box.w > box.h * 1.6 else ""
    return ", ".join(p for p in (where, scale, shape) if p)


def _pct(value: float) -> str:
    return f"{value * 100:.0f}"


def h3_layout_text(boxes: list[Box]) -> str:
    """The layout as words, one line per box, numbered as they are drawn.

    The percentages say exactly where each box is; the words say it the way a
    person would, which is what H3LayoutPrompt's "relational" mode gave.
    """
    if not boxes:
        return ""
    lines = [H3_LAYOUT_HEADER]
    for index, box in enumerate(boxes):
        box = box.clamped()
        name, _hex = h3_colour(index)
        tag = f" [{box.kind}]" if box.kind in ("text", "character") else ""
        what = box.desc.strip()
        if box.kind == "text" and box.text.strip():
            what = (what + " " if what else "") + f'with the words "{box.text.strip()}"'
        lines.append(
            f"Box {index + 1} ({name}, {_place_words(box)}; "
            f"x {_pct(box.x)}-{_pct(box.x + box.w)}%, "
            f"y {_pct(box.y)}-{_pct(box.y + box.h)}%){tag}: {what}")
    return "\n".join(lines)


def parse_h3_layout(text: str) -> list[Box]:
    """The boxes in a layout written by h3_layout_text(), in order."""
    found = []
    for line in (text or "").splitlines():
        match = _H3_LINE.match(line.strip())
        if not match:
            continue
        x0, x1, y0, y1 = (float(match.group(i)) / 100 for i in (3, 4, 5, 6))
        kind = match.group(7) or "object"
        what = match.group(8).strip()
        words = ""
        if kind == "text":
            quoted = re.search(r'(?:^| )with the words "(.*)"$', what)
            if quoted:
                words = quoted.group(1)
                what = what[:quoted.start()].strip()
        found.append(Box(x0, y0, max(0.01, x1 - x0), max(0.01, y1 - y0),
                         kind, what, words).clamped())
    return found


def split_h3_prompt(text: str) -> tuple[str, list[Box]]:
    """(the user's own words, the boxes) from a prompt that may hold a layout."""
    text = text or ""
    if not text.startswith(H3_LAYOUT_HEADER):
        return text, []
    layout, _sep, rest = text.partition("\n\n")
    return rest.strip(), parse_h3_layout(layout)


def render_layout(boxes: list[Box], size: tuple[int, int],
                  background: str | None = None, out_path=None):
    """Draw the boxes, numbered and in their colours, as <Picture 1>.

    On the scene picture when there is one - scaled to ``size`` - otherwise on
    a plain grey canvas of that size. Returns the path written (a PNG).
    """
    from pathlib import Path as _Path

    from PIL import Image, ImageDraw, ImageFont, ImageOps

    width, height = max(64, int(size[0])), max(64, int(size[1]))
    if background:
        with Image.open(background) as source:
            canvas = ImageOps.exif_transpose(source).convert("RGB")
        canvas = canvas.resize((width, height), Image.LANCZOS)
    else:
        canvas = Image.new("RGB", (width, height), (128, 128, 128))
    draw = ImageDraw.Draw(canvas)
    line = max(3, round(min(width, height) / 200))
    font_size = max(18, round(min(width, height) / 22))
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()

    for index, box in enumerate(boxes):
        box = box.clamped()
        _name, colour = h3_colour(index)
        left, top = round(box.x * width), round(box.y * height)
        right = min(width - 1, round((box.x + box.w) * width))
        bottom = min(height - 1, round((box.y + box.h) * height))
        draw.rectangle((left, top, right, bottom), outline=colour, width=line)
        label = str(index + 1)
        tag = draw.textbbox((0, 0), label, font=font)
        pad = max(4, line * 2)
        tag_w, tag_h = tag[2] - tag[0] + pad * 2, tag[3] - tag[1] + pad * 2
        draw.rectangle((left, top, left + tag_w, top + tag_h), fill=colour)
        draw.text((left + pad - tag[0], top + pad - tag[1]), label,
                  fill="white", font=font)

    if out_path is None:
        import tempfile
        handle = tempfile.NamedTemporaryFile(
            prefix="h3_layout_", suffix=".png", delete=False)
        handle.close()
        out_path = handle.name
    out_path = _Path(out_path)
    canvas.save(out_path, "PNG")
    return out_path
