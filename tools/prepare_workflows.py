"""Build the shipped H3 Image workflows from GarionHK's ComfyUI API exports.

    python tools/prepare_workflows.py            # writes workflows/image/*

The source is "MiniMax H3 Image workflow/*api.json", exported from ComfyUI
0.45.0 with Workflow -> Export (API). Each is copied, tidied and given a
hand-checked manifest - EasyAI's auto-detection takes the PE system prompt
for the user's prompt in these graphs, so nothing here is left to guessing.

What the tidying does, and why:

* The size arithmetic done with pysssss MathExpression nodes is replaced by
  ComfyUI core nodes doing the same thing (ResolutionSelector or a
  "scale total pixels" resize). One add-on fewer to install, and EasyAI's shape
  chooser can then show the size that will really come out. The workflows'
  megapixels counted 1,000,000 pixels; the core nodes count 1024 x 1024, so the
  values are converted to keep the same picture size.
* Every prompt-enhancer switch is driven by an on/off node, which is what
  EasyAI's "AI wording helper" box sets.
* The author's own picture filenames are cleared.
* The bbox workflow is rebuilt from core nodes - see build_layout().
* ComfyUI's size nodes stop at 16 megapixels, and H3 Image goes to 50 - see
  lift_size_limits().

Run it again after re-exporting a workflow; the output is deterministic.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "MiniMax H3 Image workflow"
TARGET = ROOT / "workflows" / "image"

ENGINE = "minimax-h3-image"
MP_BASIS = 1_000_000 / (1024 * 1024)

UNCENSORED_TE = r"minimax h3\qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"


def mp(value: float) -> float:
    """A workflow's 1,000,000-pixel megapixels in the core nodes' 1024² ones."""
    return round(value * MP_BASIS, 1)


def load(name: str) -> dict:
    return json.loads((SOURCE / name).read_text(encoding="utf-8"))


def b(node: str, field: str) -> dict:
    return {"node": node, "input": field}


def manifest(name: str, bindings: dict, labels: dict | None = None,
             optional: list[str] | None = None, notes: str = "",
             expose: list[str] | None = None,
             fixed_prompt: bool = False,
             reveal: list[str] | None = None,
             free_ratio: bool = False) -> dict:
    return {
        "version": 3,
        "name": name,
        "mode": "image",
        "engine": ENGINE,
        "bindings": bindings,
        "labels": labels or {},
        "optional_slots": optional or [],
        "length_unit": "frames",
        "fps": 16,
        "grow": [],
        "expose": expose or ["prompt"] + [k for k in bindings if k.startswith("image_in")],
        "ambiguous": [],
        "autodetected": False,
        "notes": notes,
        # The workflow's own prompt is shown, read-only: these workflows do
        # one job, and their text is what makes them do it.
        **({"fixed_prompt": True} if fixed_prompt else {}),
        # Picture slots shown one at a time, the next once this one is filled.
        **({"reveal": reveal} if reveal else {}),
        # The shape is set with a slider, to any width-to-height.
        **({"free_ratio": True} if free_ratio else {}),
    }


def clear_pictures(graph: dict) -> None:
    for node in graph.values():
        if node.get("class_type") == "LoadImage":
            node["inputs"]["image"] = ""


def boolean(title: str, value: bool) -> dict:
    return {"class_type": "PrimitiveBoolean", "inputs": {"value": value},
            "_meta": {"title": title}}


# --- the workflows ----------------------------------------------------------
def build_t2i(source: str, name: str, notes: str) -> tuple[dict, dict]:
    g = load(source)
    # Resolution Fix: ResolutionSelector gave only the shape, two MathExpression
    # nodes scaled it to 50 MP. Hand the budget to the selector itself.
    budget = g["125:103"]["inputs"]["value"]
    g["125:94"]["inputs"]["megapixels"] = mp(budget)
    for nid in ("125:102", "125:103", "125:104"):
        g.pop(nid)
    g["23:5"]["inputs"]["width"] = ["125:94", 0]
    g["23:5"]["inputs"]["height"] = ["125:94", 1]
    # The PE switch held its own value; give it an on/off node to read.
    g["h3_pe"] = boolean("Enable PE?", False)
    g["23:22"]["inputs"]["switch"] = ["h3_pe", 0]
    g["9"]["inputs"]["filename_prefix"] = "minimax_h3_image_t2i"
    m = manifest(name, {
        "prompt": [b("23:24", "value")],
        "model": [b("23:1", "unet_name")],
        "ratio": [b("125:94", "aspect_ratio")],
        "megapixels": [b("125:94", "megapixels")],
        "seed": [b("23:7", "seed")],
        "enhancer": [b("23:26", "json_string")],
        "output": [b("9", "filename_prefix")],
    }, notes=notes)
    return g, m


#: The prompt-helper chain of the edit graphs: TextGenerateV2, its model, its
#: instructions, the JSON reader and the on/off switch.
EDIT_PE_NODES = ("34", "35", "36", "39", "40", "41", "44", "61")


def build_edit(source: str, name: str, notes: str, pe: bool = True,
               fixed_prompt: bool = False) -> tuple[dict, dict]:
    g = load(source)
    clear_pictures(g)
    g["9"]["inputs"]["filename_prefix"] = "minimax_h3_image_edit"
    bindings = {
        "prompt": [b("43", "value")],
        "image_in": [b("45", "image")],
        "model": [b("29", "unet_name")],
        "megapixels": [b("56", "resize_type.megapixels")],
        "seed": [b("38", "seed")],
        "enhancer": [b("44", "json_string")],
        "output": [b("9", "filename_prefix")],
    }
    if not pe:
        # The prompt goes to the model as written: the helper's rewrite would
        # only blur a fixed restoration instruction, and it costs a 7 GB model.
        for nid in EDIT_PE_NODES:
            g.pop(nid)
        g["37"]["inputs"]["source"] = ["43", 0]
        del bindings["enhancer"]
    m = manifest(name, bindings,
                 labels={"image_in": "Picture 1 (the one to edit)"}, notes=notes,
                 expose=["image_in"] if fixed_prompt else None,
                 fixed_prompt=fixed_prompt)
    return g, m


def build_enlargement() -> tuple[dict, dict]:
    g = load("image_minimax_h3_image Enlargement - GarionHK api.json")
    clear_pictures(g)
    # The "Resolution Fix" subgraph scaled the picture to 50 MP keeping its
    # shape - exactly what a core "scale total pixels" resize does.
    budget = g["126:103"]["inputs"]["value"]
    for nid in ("126:102", "126:103", "126:104", "126:128"):
        g.pop(nid)
    g["127"]["inputs"] = {
        "resize_type": "scale total pixels",
        "resize_type.megapixels": mp(budget),
        "scale_method": "area",
        "input": ["45", 0],
    }
    # SaveImageKJ wrote a JPEG with no metadata into its own folder: EasyAI
    # could neither collect it reliably nor read its prompt back. Core
    # SaveImage keeps both working.
    g["129"] = {"class_type": "SaveImage",
                "inputs": {"filename_prefix": "minimax_h3_image_enlarge",
                           "images": ["42", 0]},
                "_meta": {"title": "Save Image"}}
    m = manifest("MiniMax H3 Image - Enlargement", {
        "prompt": [b("43", "value")],
        "image_in": [b("45", "image")],
        "model": [b("29", "unet_name")],
        "megapixels": [b("127", "resize_type.megapixels")],
        "seed": [b("38", "seed")],
        "output": [b("129", "filename_prefix")],
    }, labels={"image_in": "Picture to enlarge"},
        notes="Enlarges and restores a photo to the chosen size. "
              "Very large sizes need a lot of graphics memory.",
        expose=["image_in"], fixed_prompt=True)
    return g, m


def build_outpainting() -> tuple[dict, dict]:
    g = load("Minimax H3 Image Outpainting - GarionHK api.json")
    clear_pictures(g)
    budget = g["136:132"]["inputs"]["value"]
    g["136:131"]["inputs"]["megapixels"] = mp(budget)
    for nid in ("136:132", "136:133", "136:134"):
        g.pop(nid)
    g["136:129"]["inputs"]["width"] = ["136:131", 0]
    g["136:129"]["inputs"]["height"] = ["136:131", 1]
    g["9"]["inputs"]["filename_prefix"] = "minimax_h3_image_outpaint"
    # Where the photo sits in the new frame; the padding goes on the other
    # sides. Centred unless the user picks otherwise.
    g["136:129"]["inputs"]["crop_position"] = "center"
    # The PE must stay on for outpainting (it describes what fills the black
    # border), so it is not offered as a choice.
    m = manifest("MiniMax H3 Image - Outpainting", {
        "prompt": [b("43", "value")],
        "image_in": [b("138", "image")],
        "model": [b("29", "unet_name")],
        "ratio": [b("136:131", "aspect_ratio")],
        "megapixels": [b("136:131", "megapixels")],
        "seed": [b("38", "seed")],
        "position": [b("136:129", "crop_position")],
        "output": [b("9", "filename_prefix")],
    }, labels={"image_in": "Picture to expand"},
        notes="Choose the new shape and where the photo sits in it; the rest "
              "is filled in. The prompt helper always runs here.",
        expose=["image_in", "position"], fixed_prompt=True, free_ratio=True)
    return g, m


def build_ten_refs() -> tuple[dict, dict]:
    g = load("Minimax H3 Image 10 Reference Photo - GarionHK api.json")
    clear_pictures(g)
    # Draft / full megapixel switch: EasyAI's detail control replaces it.
    g["24"]["inputs"]["megapixels"] = 4
    for nid in ("20", "21", "22", "23"):
        g.pop(nid)
    # Slots 3-10 were bypassed in the editor, so the export dropped them.
    # Put them back as optional loaders.
    for n in range(3, 11):
        nid = str(40 + n)
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": ""},
                  "_meta": {"title": f"Picture {n}"}}
        g["30"]["inputs"][f"images.image_{n}"] = [nid, 0]
    g["34"]["inputs"]["filename_prefix"] = "minimax_h3_image_refs"
    bindings = {
        "prompt": [b("10", "value")],
        "image_in": [b("41", "image")],
    }
    labels = {"image_in": "Picture 1 (the one to edit)"}
    for n in range(2, 11):
        bindings[f"image_in_{n}"] = [b(str(40 + n), "image")]
        labels[f"image_in_{n}"] = f"Picture {n}"
    bindings.update({
        "model": [b("1", "unet_name")],
        "ratio": [b("24", "aspect_ratio")],
        "megapixels": [b("24", "megapixels")],
        "seed": [b("35", "noise_seed")],
        "enhancer": [b("17", "json_string")],
        "output": [b("34", "filename_prefix")],
    })
    m = manifest("MiniMax H3 Image - 10 Reference Photos", bindings, labels=labels,
                 optional=[f"image_in_{n}" for n in range(2, 11)],
                 reveal=["image_in"] + [f"image_in_{n}" for n in range(2, 11)],
                 notes="Name the pictures in the prompt as <Picture 1>, "
                       "<Picture 2>… 4 MP is a quick draft; 16 MP needs 16 GB "
                       "of graphics memory. The model is made for 6 steps.")
    return g, m


def build_layout() -> tuple[dict, dict]:
    """The bbox workflow, rebuilt "the MOSS Image way".

    The original drew its boxes in an H3BBoxCanvas node and had H3LayoutPrompt
    write the layout text, from a pack that cannot be installed reliably. Here
    EasyAI's own box editor draws the boxes, and EasyAI writes them as plain
    placement sentences (the "layout" input) joined to the user's prompt - as
    H3LayoutPrompt's "relational" mode did. No drawing of the boxes is sent:
    tested on 0.45.0, the model copies a drawing's boxes into the result, and
    prints any coordinates it is given onto the picture.

    The rest is the original: uncensored text encoder, every reference resized
    to 2 MP and a multiple of 32, 8 steps, euler / beta. Its prompt helper is
    the edit workflow's.
    """
    edit = load("image_minimax_h3_image_i2i - GarionHK api.json")
    bbox = load("h3_image_edit-bbox_refs - GarionHK api.json")
    g: dict = {}

    def keep(nid: str, src: dict, **inputs) -> None:
        node = copy.deepcopy(src[nid])
        node["inputs"].update(inputs)
        g[nid] = node

    keep("29", bbox)                                  # UNETLoader
    keep("30", bbox)                                  # CLIPLoader, uncensored
    keep("31", bbox)                                  # VAELoader
    g["30"]["inputs"]["clip_name"] = UNCENSORED_TE

    # Pictures: 1 = EasyAI's layout drawing, 2-3 = references, 4 = the clean
    # scene the boxes were drawn on.
    def picture(loader: str, title: str, slot_index: int) -> None:
        g[loader] = {"class_type": "LoadImage", "inputs": {"image": ""},
                     "_meta": {"title": title}}
        total, multiple = f"{loader}a", f"{loader}b"
        g[total] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "resize_type": "scale total pixels", "resize_type.megapixels": 2,
            "scale_method": "area", "input": [loader, 0]},
            "_meta": {"title": "Resize Image/Mask"}}
        g[multiple] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "resize_type": "scale to multiple", "resize_type.multiple": 32,
            "scale_method": "area", "input": [total, 0]},
            "_meta": {"title": "Resize Image/Mask"}}
        g["32"]["inputs"][f"images.image_{slot_index}"] = [multiple, 0]

    g["95"] = {"class_type": "ResolutionSelector", "inputs": {
        "aspect_ratio": "16:9 (Widescreen)", "megapixels": 16, "multiple": 32},
        "_meta": {"title": "Resolution Selector"}}
    g["32"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": {
        "prompt": ["37", 0], "width": ["95", 0], "height": ["95", 1],
        "clip": ["30", 0], "vae": ["31", 0]},
        "_meta": {"title": "MiniMax H3 Image Conditioning"}}
    # The scene, when there is one, is <Picture 1> - the picture being
    # edited - and the references are <Picture 2> and <Picture 3>. No drawing
    # of the boxes is sent: the model copies one into the result.
    picture("130", "Picture 1 - the scene", 1)
    picture("110", "Picture 2", 2)
    picture("120", "Picture 3", 3)

    # Words: the layout text, then the user's own prompt.
    g["45"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""},
               "_meta": {"title": "Text (layout, written by EasyAI)"}}
    keep("43", edit, value="")
    g["43"]["_meta"]["title"] = "Text (user_prompt)"
    g["46"] = {"class_type": "StringConcatenate", "inputs": {
        "string_a": ["45", 0], "string_b": ["43", 0], "delimiter": "\n\n"},
        "_meta": {"title": "Layout + prompt"}}

    # The edit workflow's prompt helper, looking at the layout picture.
    for nid in ("34", "35", "36", "39", "40", "41", "44", "37"):
        keep(nid, edit)
    g["40"]["inputs"]["replace"] = ["46", 0]
    g["34"]["inputs"]["images.image1"] = ["130b", 0]
    g["41"]["inputs"]["on_false"] = ["46", 0]
    g["61"] = boolean("Enable PE?", False)
    g["41"]["inputs"]["switch"] = ["61", 0]

    keep("33", bbox, conditioning=["32", 0])
    keep("38", bbox, model=["29", 0], positive=["32", 0],
         negative=["33", 0], latent_image=["32", 1])
    keep("42", bbox, samples=["38", 0], vae=["31", 0])
    g["9"] = {"class_type": "SaveImage", "inputs": {
        "filename_prefix": "minimax_h3_image_layout", "images": ["42", 0]},
        "_meta": {"title": "Save Image"}}

    m = manifest("MiniMax H3 Image - Layout Edit (boxes)", {
        "prompt": [b("43", "value")],
        "image_in": [b("130", "image")],
        "image_in_2": [b("110", "image")],
        "image_in_3": [b("120", "image")],
        "model": [b("29", "unet_name")],
        "ratio": [b("95", "aspect_ratio")],
        "megapixels": [b("95", "megapixels")],
        "seed": [b("38", "seed")],
        "enhancer": [b("44", "json_string")],
        "boxes": [b("45", "value")],
        "layout": [b("45", "value")],
        "output": [b("9", "filename_prefix")],
    }, labels={
        "image_in": "Picture 1 - the scene to edit (optional)",
        "image_in_2": "Picture 2",
        "image_in_3": "Picture 3",
    }, optional=["image_in", "image_in_2", "image_in_3"],
        notes="Draw boxes and say what goes in each, e.g. \"picture 2 a man "
              "lying on the sofa\". The scene is <Picture 1>, the references "
              "<Picture 2> and <Picture 3>. 16 MP follows the layout best. Uses "
              "the uncensored text encoder.")
    return g, m


BUILDS = {
    "MiniMax H3 Image - Text to Image - GarionHK": lambda: build_t2i(
        "image_minimax_h3_image_t2i - GarionHK api.json",
        "MiniMax H3 Image - Text to Image",
        "Type what you want. The model is made for 6 steps."),
    "MiniMax H3 Image - Text to Image Uncensored - GarionHK": lambda: build_t2i(
        "image_minimax_h3_image_t2i Uncensor - GarionHK api.json",
        "MiniMax H3 Image - Text to Image Uncensored",
        "Text to Image with the uncensored text encoder."),
    "MiniMax H3 Image - Edit - GarionHK": lambda: build_edit(
        "image_minimax_h3_image_i2i - GarionHK api.json",
        "MiniMax H3 Image - Edit",
        "Say what to change; refer to the picture as <picture 1>."),
    "MiniMax H3 Image - Photo Repair - GarionHK": lambda: build_edit(
        "image_minimax_h3_image_i2i Photo Repair- GarionHK api.json",
        "MiniMax H3 Image - Photo Repair",
        "Restores old or damaged photos.", pe=False, fixed_prompt=True),
    "MiniMax H3 Image - Enlargement - GarionHK": build_enlargement,
    "MiniMax H3 Image - Outpainting - GarionHK": build_outpainting,
    "MiniMax H3 Image - 10 Reference Photos - GarionHK": build_ten_refs,
    "MiniMax H3 Image - Layout Edit (boxes) - GarionHK": build_layout,
}


def lift_size_limits(graph: dict, man: dict) -> None:
    """Let every workflow reach 50 megapixels.

    ResolutionSelector and a "scale total pixels" resize both refuse more than
    16 MP, so Text to Image's 50 was rejected outright (the originals did this
    arithmetic in pysssss MathExpression nodes, which have no such limit).

    * A ResolutionSelector stays as the record of the shape and budget - EasyAI
      reads it to work out the size, exactly as the node would - but nothing is
      wired to it any more: width and height go in as plain numbers, which
      EasyAI writes. ComfyUI only checks nodes that lead to an output, so its
      16 MP limit no longer applies.
    * A "scale total pixels" resize is followed by a "scale by multiplier" one.
      EasyAI keeps the first within 16 MP and lets the second make up the rest
      (see app.workflows.patch.lift_total_pixels).
    """
    sys.path.insert(0, str(ROOT))
    from app.ratios import solve_for

    bindings = man["bindings"]
    for ratio in bindings.get("ratio", []):
        rs = ratio["node"]
        node = graph[rs]
        if node["class_type"] != "ResolutionSelector":
            continue
        shape = node["inputs"]["aspect_ratio"].split(" ")[0]
        size = solve_for(shape, float(node["inputs"]["megapixels"]),
                         int(node["inputs"]["multiple"]))
        for nid, other in graph.items():
            for field, value in other["inputs"].items():
                if value in ([rs, 0], [rs, 1]):
                    axis = "width" if value[1] == 0 else "height"
                    other["inputs"][field] = size[value[1]]
                    bindings.setdefault(axis, []).append(b(nid, field))

    for budget in bindings.get("megapixels", []):
        nid = budget["node"]
        node = graph[nid]
        if (node["class_type"] != "ResizeImageMaskNode"
                or node["inputs"].get("resize_type") != "scale total pixels"):
            continue
        extra = f"{nid}x"
        for other in graph.values():
            for field, value in other["inputs"].items():
                if value == [nid, 0]:
                    other["inputs"][field] = [extra, 0]
        graph[extra] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "resize_type": "scale by multiplier", "resize_type.multiplier": 1.0,
            "scale_method": "lanczos", "input": [nid, 0]},
            "_meta": {"title": "Past 16 MP (set by EasyAI)"}}


def check(graph: dict) -> list[str]:
    """Every link must point at a node that exists."""
    problems = []
    for nid, node in graph.items():
        for field, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                if value[0] not in graph:
                    problems.append(f"{nid}.{field} -> missing {value[0]}")
    return problems


def write_all(target: Path = TARGET) -> list[Path]:
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, build in BUILDS.items():
        graph, man = build()
        lift_size_limits(graph, man)
        problems = check(graph)
        if problems:
            raise SystemExit(f"{stem}: broken links: {problems}")
        for suffix, data in ((".json", graph), (".manifest.json", man)):
            path = target / f"{stem}{suffix}"
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            written.append(path)
    return written


def record_shipped(written: list[Path]) -> Path:
    """Add this build's manifests to the list of every manifest ever shipped.

    The program replaces an installed manifest only while it is still exactly
    one of these, so a newer workflow never runs with an older manifest and a
    manifest changed in Set up... is left alone (app.config).
    """
    sys.path.insert(0, str(ROOT))
    from app.config import SHIPPED_MANIFESTS, manifest_fingerprint

    ledger = ROOT / "workflows" / SHIPPED_MANIFESTS
    try:
        known = set(json.loads(ledger.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        known = set()
    known |= {manifest_fingerprint(p.read_bytes()) for p in written
              if p.name.endswith(".manifest.json")}
    ledger.write_text(json.dumps(sorted(known), indent=2) + "\n", encoding="utf-8")
    return ledger


if __name__ == "__main__":
    written = write_all()
    for path in written:
        print("wrote", path.relative_to(ROOT))
    print("wrote", record_shipped(written).relative_to(ROOT))
    sys.exit(0)
