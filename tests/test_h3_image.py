"""MiniMax H3 Image: the shipped workflows, the prompt helper and the layout."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app import boxes as layout_boxes                       # noqa: E402
from app.boxes import Box                                   # noqa: E402
from app.prompts import read_prompt                         # noqa: E402
from app.ratios import guess_engine                         # noqa: E402
from app.workflows import loader                            # noqa: E402
from app.workflows.patch import (                           # noqa: E402
    LAYOUT_PICTURE, GenerationRequest, apply, is_drawn_layout,
)

IMAGE = ROOT / "workflows" / "image"
RATIOS = ["1:1 (Square)", "16:9 (Widescreen)", "9:16 (Portrait Widescreen)"]


def workflows():
    return {w.name: w for w in loader.scan(ROOT / "workflows", "image",
                                           auto_write_manifest=False)}


def by(fragment: str):
    return next(w for name, w in workflows().items() if fragment in name)


def links_ok(graph: dict) -> list:
    return [(n, f) for n, node in graph.items()
            for f, v in (node.get("inputs") or {}).items()
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)
            and v[0] not in graph]


def request_for(wf, **kw) -> GenerationRequest:
    req = GenerationRequest(prompt="a red bicycle", ratio="16:9", seed=7, **kw)
    for key in wf.manifest.file_slots():
        if not wf.manifest.is_optional(key):
            req.files[key] = "x.png"
            req.uploaded[key] = "x.png"
    return req


def test_the_shipped_files_match_the_build_script(tmp_path):
    import prepare_workflows

    prepare_workflows.write_all(tmp_path)
    for built in tmp_path.iterdir():
        shipped = IMAGE / built.name
        assert shipped.is_file(), built.name
        assert json.loads(built.read_text("utf-8")) == json.loads(
            shipped.read_text("utf-8")), f"{built.name} is stale: run tools/prepare_workflows.py"


def test_all_eight_workflows_load():
    names = sorted(workflows())
    assert len(names) == 8, names
    for wf in workflows().values():
        assert wf.manifest.engine == "minimax-h3-image"
        assert guess_engine(wf.graph) == "minimax-h3-image"


@pytest.mark.parametrize("enhance", [True, False])
def test_every_workflow_patches_into_a_whole_graph(enhance):
    for wf in workflows().values():
        req = request_for(wf, megapixels=4.0, enhance=enhance)
        graph, report = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
        assert not links_ok(graph), wf.name
        assert not report.skipped, (wf.name, report.skipped)


def test_the_prompt_goes_to_the_users_words_not_the_system_prompt():
    for wf in workflows().values():
        binding = wf.manifest.get("prompt")
        title = wf.graph[binding.node]["_meta"]["title"].lower()
        assert "system" not in title and "task" not in title, wf.name


def test_switching_the_helper_off_never_loads_its_model():
    for wf in workflows().values():
        if not wf.manifest.has("enhancer"):
            continue
        off, _ = apply(wf.graph, wf.manifest, request_for(wf, enhance=False),
                       ratio_options=RATIOS)
        assert not any(n["class_type"] == "TextGenerateV2" for n in off.values()), wf.name
        on, _ = apply(wf.graph, wf.manifest, request_for(wf, enhance=True),
                      ratio_options=RATIOS)
        switches = [n for n in on.values() if n["class_type"] == "ComfySwitchNode"
                    and "on_true" in n["inputs"]]
        assert any(s["inputs"]["switch"] is True for s in switches), wf.name


def test_outpainting_always_runs_its_helper():
    wf = by("Outpainting")
    assert not wf.manifest.has("enhancer")
    graph, _ = apply(wf.graph, wf.manifest, request_for(wf), ratio_options=RATIOS)
    assert any(n["class_type"] == "TextGenerateV2" for n in graph.values())


def test_no_pysssss_or_unknown_packs_are_needed():
    used = {n["class_type"] for wf in workflows().values() for n in wf.graph.values()}
    assert not any("pysssss" in c for c in used)
    assert not {"H3BBoxCanvas", "H3LayoutPrompt", "SetNode", "GetNode",
                "VHS_LoadImagePath", "SaveImageKJ"} & used


def test_megapixels_reach_the_size_node():
    wf = workflows()["MiniMax H3 Image - Text to Image"]
    graph, report = apply(wf.graph, wf.manifest, request_for(wf, megapixels=12.0),
                          ratio_options=RATIOS)
    node = graph[wf.manifest.get("megapixels").node]
    assert node["inputs"]["megapixels"] == 12.0
    assert node["inputs"]["aspect_ratio"] == "16:9 (Widescreen)"


def test_unused_reference_pictures_leave_with_their_resizes():
    wf = by("Layout")
    req = request_for(wf, boxes=[])
    req.files["image_in_3"] = req.uploaded["image_in_3"] = "b.png"
    graph, _ = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
    assert not links_ok(graph)
    images = {k: v for k, v in graph["32"]["inputs"].items() if k.startswith("images.")}
    assert list(images) == ["images.image_1"], "picture 3 moves up to picture 1"
    loaders = [n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage"]
    assert loaders == ["b.png"]


# --- the layout -------------------------------------------------------------
BOXES = [Box(0.15, 0.22, 0.21, 0.54, desc="picture 2 a man lying on the sofa"),
         Box(0.6, 0.02, 0.16, 0.56, "text", "a shop sign", "OPEN")]


def test_layout_text_round_trips():
    text = layout_boxes.h3_layout_text(BOXES)
    back = layout_boxes.parse_h3_layout(text)
    assert [b.desc for b in back] == ["picture 2 a man lying on the sofa", "a shop sign"]
    assert back[1].kind == "text" and back[1].text == "OPEN"
    assert back[0].x == pytest.approx(0.15) and back[0].h == pytest.approx(0.54)
    assert layout_boxes.split_h3_prompt(text + "\n\nat sunset") == ("at sunset", back)
    assert layout_boxes.split_h3_prompt("plain words") == ("plain words", [])


def test_layout_is_drawn_in_its_colours(tmp_path):
    from PIL import Image

    out = layout_boxes.render_layout(BOXES, (1376, 768), out_path=tmp_path / "l.png")
    with Image.open(out) as picture:
        assert picture.size == (1376, 768)
        left_edge = picture.getpixel((round(0.15 * 1376) + 1, round(0.5 * 768)))
    assert left_edge == (0xe5, 0x39, 0x35)


def test_layout_on_a_scene_takes_its_size(tmp_path):
    from PIL import Image

    scene = tmp_path / "scene.png"
    Image.new("RGB", (400, 300), (10, 200, 10)).save(scene)
    out = layout_boxes.render_layout(BOXES[:1], (800, 600), background=str(scene),
                                     out_path=tmp_path / "l.png")
    with Image.open(out) as picture:
        assert picture.size == (800, 600)
        assert picture.getpixel((700, 550)) == (10, 200, 10)


def test_boxes_become_picture_one_and_words():
    wf = by("Layout")
    assert is_drawn_layout(wf.graph, wf.manifest)
    req = request_for(wf, boxes=BOXES)
    req.uploaded[LAYOUT_PICTURE] = "layout.png"
    graph, report = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
    assert "boxes:2" in report.applied
    assert graph["100"]["inputs"]["image"] == "layout.png"
    assert graph["32"]["inputs"]["images.image_1"] == ["100b", 0]
    assert graph["45"]["inputs"]["value"].startswith(layout_boxes.H3_LAYOUT_HEADER)
    assert graph["46"]["inputs"]["string_b"] == ["43", 0]


def test_no_boxes_is_a_plain_prompt():
    wf = by("Layout")
    graph, report = apply(wf.graph, wf.manifest, request_for(wf, boxes=[], enhance=False),
                          ratio_options=RATIOS)
    assert "boxes:none" in report.applied
    assert "100" not in graph and "45" not in graph and "46" not in graph
    assert graph["37"]["inputs"]["source"] == ["43", 0]
    assert not links_ok(graph)


def test_the_layout_loader_is_not_offered_as_a_picture():
    wf = by("Layout")
    assert wf.manifest.file_slots() == ["image_in", "image_in_2", "image_in_3"]


def test_a_finished_picture_gives_back_its_boxes(tmp_path):
    from PIL import Image, PngImagePlugin

    wf = by("Layout")
    req = request_for(wf, boxes=BOXES)
    req.uploaded[LAYOUT_PICTURE] = "layout.png"
    graph, _ = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(graph))
    path = tmp_path / "minimax_h3_image_layout_00001_.png"
    Image.new("RGB", (64, 36)).save(path, pnginfo=info)

    found = read_prompt(path, list(workflows().values()))
    words, back = layout_boxes.split_h3_prompt(found.prompt)
    assert words == "a red bicycle"
    assert [b.desc for b in back] == [b.desc for b in BOXES]


def test_reading_an_edit_gives_the_users_words(tmp_path):
    from PIL import Image, PngImagePlugin

    wf = by("- Edit")
    graph, _ = apply(wf.graph, wf.manifest, request_for(wf, enhance=True),
                     ratio_options=RATIOS)
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(graph))
    path = tmp_path / "picture.png"
    Image.new("RGB", (64, 64)).save(path, pnginfo=info)
    found = read_prompt(path, list(workflows().values()))
    assert found.prompt == "a red bicycle"
