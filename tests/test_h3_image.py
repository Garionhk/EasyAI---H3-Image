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
    H3_LAYOUT_RECORD, GenerationRequest, apply, is_written_layout,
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


def test_boxes_are_told_in_plain_words_and_kept_exactly():
    wf = by("Layout")
    assert is_written_layout(wf.graph, wf.manifest)
    graph, report = apply(wf.graph, wf.manifest, request_for(wf, boxes=BOXES),
                          ratio_options=RATIOS)
    assert "boxes:2" in report.applied
    words = graph["45"]["inputs"]["value"]
    assert words.startswith("Place picture 2 a man lying on the sofa in the ")
    assert '"OPEN"' in words
    assert not any(ch.isdigit() for ch in words.replace("picture 2", "")),         "numbers in the prompt get printed on the picture"
    assert graph["45"]["_meta"][H3_LAYOUT_RECORD] == layout_boxes.h3_layout_text(BOXES)
    assert graph["46"]["inputs"]["string_b"] == ["43", 0]
    assert not any(n["class_type"] == "LoadImage" and not n["inputs"]["image"]
                   for n in graph.values()), "no drawing is sent"
    assert not links_ok(graph)


def test_with_a_scene_the_scene_is_picture_one():
    wf = by("Layout")
    req = request_for(wf, boxes=BOXES)
    for slot in ("image_in", "image_in_2"):
        req.files[slot] = req.uploaded[slot] = f"{slot}.png"
    graph, _ = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
    images = {k: v for k, v in graph["32"]["inputs"].items() if k.startswith("images.")}
    assert images == {"images.image_1": ["130b", 0], "images.image_2": ["110b", 0]}
    assert not links_ok(graph)


def test_no_boxes_is_a_plain_prompt():
    wf = by("Layout")
    graph, report = apply(wf.graph, wf.manifest, request_for(wf, boxes=[], enhance=False),
                          ratio_options=RATIOS)
    assert "boxes:none" in report.applied
    assert "45" not in graph and "46" not in graph
    assert graph["37"]["inputs"]["source"] == ["43", 0]
    assert not links_ok(graph)


def test_the_layout_offers_the_scene_and_two_references():
    wf = by("Layout")
    assert wf.manifest.file_slots() == ["image_in", "image_in_2", "image_in_3"]


def test_a_finished_picture_gives_back_its_boxes(tmp_path):
    from PIL import Image, PngImagePlugin

    wf = by("Layout")
    req = request_for(wf, boxes=BOXES)
    graph, _ = apply(wf.graph, wf.manifest, req, ratio_options=RATIOS)
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(graph))
    path = tmp_path / "minimax_h3_image_layout_00001_.png"
    Image.new("RGB", (64, 36)).save(path, pnginfo=info)

    found = read_prompt(path, list(workflows().values()))
    words, back = layout_boxes.split_h3_prompt(found.prompt)
    assert words == "a red bicycle"
    assert [b.desc for b in back] == [b.desc for b in BOXES]
    assert back[0].x == pytest.approx(BOXES[0].x, abs=0.01)
    assert back[1].kind == "text" and back[1].text == "OPEN"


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


def test_a_model_in_another_folder_is_used_not_reported_missing():
    from app.comfy import objectinfo

    wf = by("- Edit")
    pe = next(n for n in wf.graph.values() if n["class_type"] == "CLIPLoader"
              and "qwen3.5" in n["inputs"]["clip_name"])
    raw = {c: {"input": {"required": {}}} for c in
           {n["class_type"] for n in wf.graph.values()}}
    files = [n["inputs"][f] for n in wf.graph.values() for f in ("clip_name",)
             if f in n["inputs"] and n is not pe] + ["Moss\qwen3.5_9b_w4a8_gptq.safetensors"]
    raw["CLIPLoader"]["input"]["required"]["clip_name"] = [files]
    caps = objectinfo.Capabilities(node_types=set(raw), raw=raw, available=True)
    objectinfo.check(wf, caps)
    assert wf.missing_models == []
    assert pe["inputs"]["clip_name"] == "Moss\qwen3.5_9b_w4a8_gptq.safetensors"


@pytest.mark.parametrize("asked,sent", [(1.0, 4.0), (60.0, 50.0), (12.0, 12.0)])
def test_every_workflow_runs_between_four_and_fifty_megapixels(asked, sent):
    for wf in workflows().values():
        binding = wf.manifest.get("megapixels")
        built = wf.graph[binding.node]["inputs"][binding.input]
        assert 4.0 <= built <= 50.0, (wf.name, built)
        graph, _ = apply(wf.graph, wf.manifest, request_for(wf, megapixels=asked),
                         ratio_options=RATIOS)
        value = graph[binding.node]["inputs"][binding.input]
        follower = graph.get(binding.node + "x")
        if follower:      # past 16 MP the rest is a multiplier on both sides
            value *= follower["inputs"]["resize_type.multiplier"] ** 2
        assert value == pytest.approx(sent, rel=1e-3), wf.name


def test_the_detail_control_offers_four_to_fifty(tmp_path):
    from PySide6.QtWidgets import QApplication

    from app.config import Config
    from app.ratios import megapixel_limits
    from app.ui.widgets import MegapixelPicker

    QApplication.instance() or QApplication([])
    cfg = Config(tmp_path / "settings.json")
    picker = MegapixelPicker()
    picker.configure(cfg, "image", current=47.7, limits=megapixel_limits("minimax-h3-image"))
    assert (picker.slider.minimum(), picker.slider.maximum()) == (400, 5000)
    assert picker.megapixels() == 47.7
    picker.set_megapixels(1.0)
    assert picker.megapixels() == 4.0


def _reachable(graph: dict) -> set[str]:
    """The nodes ComfyUI validates: everything an output node depends on."""
    todo = [n for n, node in graph.items() if node["class_type"] in ("SaveImage", "PreviewAny")]
    seen = set()
    while todo:
        nid = todo.pop()
        if nid in seen or nid not in graph:
            continue
        seen.add(nid)
        for v in graph[nid]["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                todo.append(v[0])
    return seen


@pytest.mark.parametrize("asked", [4.0, 16.0, 47.7, 50.0])
def test_no_node_comfyui_checks_goes_past_its_limit(asked):
    """ResolutionSelector and "scale total pixels" refuse more than 16 MP."""
    for wf in workflows().values():
        graph, report = apply(wf.graph, wf.manifest, request_for(wf, megapixels=asked),
                              ratio_options=RATIOS)
        live = _reachable(graph)
        for nid in live:
            node, inputs = graph[nid], graph[nid]["inputs"]
            assert node["class_type"] != "ResolutionSelector", (wf.name, nid)
            if inputs.get("resize_type") == "scale total pixels":
                assert inputs["resize_type.megapixels"] <= 16.0, (wf.name, nid)
            if inputs.get("resize_type") == "scale by multiplier":
                assert 1.0 <= inputs["resize_type.multiplier"] <= 8.0, (wf.name, nid)
            for axis in ("width", "height"):
                if isinstance(inputs.get(axis), int):
                    assert 0 < inputs[axis] <= 16384, (wf.name, nid, axis)


def test_text_to_image_at_fifty_megapixels_gets_a_fifty_megapixel_size():
    wf = workflows()["MiniMax H3 Image - Text to Image"]
    graph, report = apply(wf.graph, wf.manifest, request_for(wf, megapixels=47.7),
                          ratio_options=RATIOS)
    cond = next(n for n in graph.values() if n["class_type"] == "MiniMaxH3ImageConditioning")
    w, h = cond["inputs"]["width"], cond["inputs"]["height"]
    assert (w, h) == (report.width, report.height)
    assert w % 32 == 0 and h % 32 == 0 and abs(w / h - 16 / 9) < 0.02
    assert 49e6 < w * h < 51e6


def test_enlargement_past_sixteen_megapixels_uses_the_multiplier():
    wf = by("Enlargement")
    graph, _ = apply(wf.graph, wf.manifest, request_for(wf, megapixels=47.7),
                     ratio_options=RATIOS)
    binding = wf.manifest.get("megapixels")
    first = graph[binding.node]["inputs"][binding.input]
    then = graph[binding.node + "x"]["inputs"]["resize_type.multiplier"]
    assert first == 16.0
    assert first * then ** 2 == pytest.approx(47.7, rel=1e-3)
    small, _ = apply(wf.graph, wf.manifest, request_for(wf, megapixels=8.0),
                     ratio_options=RATIOS)
    assert small[binding.node]["inputs"][binding.input] == 8.0
    assert small[binding.node + "x"]["inputs"]["resize_type.multiplier"] == 1.0


def test_a_partly_rejected_workflow_is_reported_not_run():
    """ComfyUI queues what passed and drops the Save node; that is a failure."""
    from app.comfy.client import ComfyClient, PromptRejected

    class Reply:
        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    posted = []

    class Session:
        def post(self, url, json=None, timeout=None):
            posted.append((url, json))
            if url.endswith("/prompt"):
                return Reply({"prompt_id": "abc", "number": 1, "node_errors": {
                    "125:94": {"class_type": "ResolutionSelector", "errors": [{
                        "type": "value_bigger_than_max",
                        "message": "Value bigger than max", "details":
                        "megapixels: 47.7 bigger than max of 16.0"}]}}})
            return Reply({})

    client = ComfyClient("127.0.0.1:8188")
    client.session = Session()
    with pytest.raises(PromptRejected) as raised:
        client.queue({"1": {"class_type": "SaveImage", "inputs": {}}})
    assert "bigger than max of 16.0" in str(raised.value)
    assert posted[-1] == ("http://127.0.0.1:8188/queue", {"delete": ["abc"]})


def test_layout_edit_opens_at_sixteen_megapixels():
    wf = by("Layout")
    binding = wf.manifest.get("megapixels")
    assert wf.graph[binding.node]["inputs"][binding.input] == 16


def test_an_untouched_manifest_is_updated_and_an_edited_one_kept(tmp_path):
    """A newer graph must not run with an older manifest - unless the user
    changed that manifest in Set up..., when it is theirs."""
    import shutil
    import subprocess

    from app.config import copy_shipped_workflows

    target = tmp_path / "workflows"
    image = target / "image"
    image.mkdir(parents=True)
    t2i = "MiniMax H3 Image - Text to Image - GarionHK.manifest.json"
    layout = "MiniMax H3 Image - Layout Edit (boxes) - GarionHK.manifest.json"
    old = subprocess.run(["git", "show", "d292a2e:workflows/image/" + t2i],
                         cwd=ROOT, capture_output=True).stdout
    if not old:
        pytest.skip("v1.0.0 is not in this checkout's history")
    (image / t2i).write_bytes(old)                  # exactly as v1.0.0 installed it
    edited = json.loads((IMAGE / layout).read_text("utf-8"))
    edited["notes"] = "my own notes"
    (image / layout).write_text(json.dumps(edited), encoding="utf-8")

    copy_shipped_workflows(target, ROOT / "workflows")
    assert (image / t2i).read_bytes() == (IMAGE / t2i).read_bytes()
    assert json.loads((image / layout).read_text("utf-8"))["notes"] == "my own notes"
    assert not (target / "shipped-manifests.json").exists()
    shutil.rmtree(target)


# --- v1.0.1: one-job workflows, Outpainting position --------------------------
@pytest.mark.parametrize("fragment", ["Photo Repair", "Enlargement", "Outpainting"])
def test_one_job_workflows_keep_their_own_prompt(fragment):
    wf = by(fragment)
    assert wf.manifest.fixed_prompt
    assert "prompt" not in wf.manifest.expose
    binding = wf.manifest.get("prompt")
    own = wf.graph[binding.node]["inputs"][binding.input]
    graph = apply(wf.graph, wf.manifest, request_for(wf))[0]
    assert graph[binding.node]["inputs"][binding.input] == own


@pytest.mark.parametrize("fragment", ["Text to Image", "Image - Edit", "10 Reference"])
def test_other_workflows_still_take_the_users_prompt(fragment):
    wf = by(fragment)
    assert not wf.manifest.fixed_prompt
    binding = wf.manifest.get("prompt")
    graph = apply(wf.graph, wf.manifest, request_for(wf))[0]
    assert graph[binding.node]["inputs"][binding.input] == "a red bicycle"


def test_photo_repair_has_no_prompt_helper():
    wf = by("Photo Repair")
    assert not wf.manifest.has("enhancer")
    kinds = {n["class_type"] for n in wf.graph.values()}
    assert "TextGenerateV2" not in kinds and "ComfySwitchNode" not in kinds
    assert not links_ok(wf.graph)


@pytest.mark.parametrize("where", ["center", "top", "bottom", "left", "right"])
def test_outpainting_places_the_photo_where_asked(where):
    wf = by("Outpainting")
    graph = apply(wf.graph, wf.manifest, request_for(wf, position=where))[0]
    assert graph["136:129"]["inputs"]["crop_position"] == where


def test_outpainting_ignores_an_unknown_position():
    wf = by("Outpainting")
    graph = apply(wf.graph, wf.manifest, request_for(wf, position="sideways"))[0]
    assert graph["136:129"]["inputs"]["crop_position"] == "center"


def test_free_shapes_are_read_and_written():
    from app.ratios import free_ratio_text, parse_ratio, solve_for

    assert parse_ratio("16:9") == (16, 9)
    assert parse_ratio("1.85:1") == (1.85, 1.0)
    assert parse_ratio("rubbish") == (1, 1)
    assert free_ratio_text(1.5) == "1.5:1"
    assert free_ratio_text(0.4) == "1:2.5"
    assert free_ratio_text(99) == "4:1"
    assert solve_for("1.5:1", 4, 32) == solve_for("3:2", 4, 32)


def test_outpainting_takes_any_shape_from_the_slider():
    from app.ratios import solve_for

    wf = by("Outpainting")
    assert wf.manifest.free_ratio and wf.manifest.can_set_size
    req = request_for(wf, megapixels=8.0)
    req.ratio = "1.85:1"
    graph = apply(wf.graph, wf.manifest, req)[0]
    width, height = graph["136:129"]["inputs"]["width"], graph["136:129"]["inputs"]["height"]
    assert (width, height) == solve_for("1.85:1", 8.0, 32)
    assert width / height == pytest.approx(1.85, rel=0.02)
    assert width % 32 == 0 and height % 32 == 0


def test_only_outpainting_offers_the_shape_slider():
    free = {name for name, w in workflows().items() if w.manifest.free_ratio}
    assert len(free) == 1 and "Outpainting" in next(iter(free))


def test_the_shape_slider_sets_any_shape_and_follows_the_chips():
    from PySide6.QtWidgets import QApplication

    from app.ui.widgets import RatioPicker

    QApplication.instance() or QApplication([])
    picker = RatioPicker()
    picker.set_engine("minimax-h3-image")
    picker.set_free(True)
    assert not picker._free_row.isHidden()

    picker.free_slider.setValue(30)                  # 4 ** 0.3 = 1.52
    assert picker.current_ratio() == "1.52:1"
    assert not any(chip.isChecked() for chip in picker._chips.values())
    assert "1.52:1" in picker.detail.text()

    picker._chips["9:16"].click()
    assert picker.current_ratio() == "9:16"
    assert picker.free_slider.value() < 0

    picker.free_slider.setValue(0)
    assert picker.current_ratio() == "1:1" and picker._chips["1:1"].isChecked()

    picker.free_slider.setValue(-100)
    assert picker.current_ratio() == "1:4"

    picker.set_free(False)
    assert picker._free_row.isHidden()
    assert picker.current_ratio() in picker._chips
