"""EasyAI - H3 Image Setup: the catalogue, the folder check and the install."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from setup import models, steps                              # noqa: E402
from app.setup import nodes                                  # noqa: E402

LOADER_FIELDS = ("unet_name", "clip_name", "vae_name")


def workflow_models() -> set[str]:
    names = set()
    for path in (ROOT / "workflows" / "image").glob("*.json"):
        if path.name.endswith(".manifest.json"):
            continue
        for node in json.loads(path.read_text("utf-8")).values():
            for field in LOADER_FIELDS:
                value = node["inputs"].get(field)
                if isinstance(value, str):
                    names.add(value)
    return names


def test_catalog_names_are_what_the_workflows_ask_for():
    names = {m.name for m in models.models_in(list(models.load_catalog()["groups"]))}
    assert names == workflow_models()


def test_every_entry_has_a_url_and_size():
    for m in models.models_in(list(models.load_catalog()["groups"])):
        assert m.url.startswith("https://huggingface.co/") and m.bytes > 0, m.key


def test_default_groups_exist_and_leave_uncensored_off():
    groups = models.load_catalog()["groups"]
    assert set(steps.Choices.model_groups) <= set(groups)
    assert "uncensored" in groups and "uncensored" not in steps.Choices.model_groups


def test_only_easyai_folders_are_accepted(tmp_path):
    assert not steps.looks_like_easyai(tmp_path)
    (tmp_path / "settings.json").write_text("{}")
    assert not steps.looks_like_easyai(tmp_path), "settings.json alone is not EasyAI"
    (tmp_path / "EasyAI.exe").write_bytes(b"")
    assert steps.looks_like_easyai(tmp_path)


def test_the_needed_add_on_is_kjnodes():
    assert [p.name for p in nodes.REQUIRED] == ["comfyui-kjnodes"]
    assert nodes.REQUIRED[0].zip_url.endswith("/node.zip")


def test_registry_zips_are_not_unwrapped_but_github_ones_are(tmp_path):
    import io
    import zipfile

    def make(names):
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w") as z:
            for name in names:
                z.writestr(name, "x")
        return zipfile.ZipFile(io.BytesIO(blob.getvalue()))

    nodes.Installer._extract(make(["__init__.py", "nodes/a.py"]), tmp_path / "flat")
    assert (tmp_path / "flat" / "__init__.py").is_file()
    nodes.Installer._extract(make(["repo-main/__init__.py", "repo-main/b.py"]),
                             tmp_path / "wrapped")
    assert (tmp_path / "wrapped" / "__init__.py").is_file()


def test_install_into_a_fake_easyai_never_touches_its_settings(tmp_path, monkeypatch):
    easyai = tmp_path / "EasyAI"
    easyai.mkdir()
    (easyai / "EasyAI.exe").write_bytes(b"")
    comfy = tmp_path / "ComfyUI_windows_portable"
    (comfy / "ComfyUI" / "custom_nodes").mkdir(parents=True)
    # The version EasyAI installs - see app.COMFYUI_VERSION.
    (comfy / "ComfyUI" / "comfyui_version.py").write_text('__version__ = "0.48.2"\n')
    theirs = json.dumps({"comfyui_dir": str(comfy), "comfyui_launcher": "run.bat"})
    (easyai / "settings.json").write_text(theirs)

    # No network: the add-on and the models are already "there".
    monkeypatch.setattr(nodes, "survey", lambda caps, folder: [])
    choices = steps.Choices(easyai_dir=easyai, model_groups=())
    report = steps.Installer(choices).run()

    assert (easyai / "settings.json").read_text() == theirs
    data = easyai / "EasyAI - H3 Image"
    assert (data / "output").is_dir()
    assert (data / "workflows" / "image").is_dir()
    assert any((data / "workflows" / "image").glob("*Layout Edit*.json"))
    ours = json.loads((data / "settings.json").read_text("utf-8"))
    assert ours["comfyui_dir"] == str(comfy)
    assert ours["first_run_done"] is True
    assert not report.failed, report.failed
