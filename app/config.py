"""Persistent user settings.

Follows the pattern from PhotoBooth-WEBUI: a defaults dict merged with whatever
is on disk, so adding a new setting in code never breaks an existing
settings.json. Writes go through a temp file + os.replace so a crash mid-save
can't leave a truncated config behind.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from app.paths import data_dir, frozen, install_dir

# Where the user's own things go: the project folder when running from source,
# the folder holding the .exe in a built copy. Never the unpacked bundle - that
# is a temporary folder, and settings written there would vanish on exit.
ROOT = data_dir()


def _sibling_settings() -> Path:
    """EasyAI's own settings.json.

    A built copy sits inside EasyAI's folder, so EasyAI's settings file is
    right beside our exe. From a source checkout there is no installation to
    be inside, so the installed EasyAI this program is set up against is used
    (EASYAI_DIR overrides it); a missing file simply means our own settings
    are kept.
    """
    if frozen():
        return install_dir() / "settings.json"
    return Path(os.environ.get("EASYAI_DIR") or r"D:\ai-tools\EasyAI") / "settings.json"


#: EasyAI already knows where ComfyUI lives, and this program runs on EasyAI's
#: ComfyUI, so EasyAI's answer is used on every start. A module-level constant
#: so a test can replace it.
SIBLING_SETTINGS = _sibling_settings()

DEFAULTS = {
    # --- ComfyUI backend ---
    "comfyui_dir": r"C:\AI ComfyUI - New Version\ComfyUI_windows_portable",
    "comfyui_launcher": "run_nvidia_gpu.bat",
    "comfyui_server": "127.0.0.1:8188",
    "auto_launch": True,
    "launch_timeout": 300,      # seconds to wait for the engine to come up
    "job_timeout": 1800,        # seconds a single generation may take
    #: On by default: if EasyAI started ComfyUI, EasyAI should take it away
    #: again. Leaving it running holds on to all of the graphics memory, and a
    #: beginner has no idea there is a second program to close.
    "stop_engine_on_exit": True,
    #: "Close EasyAI when the queue is empty", the switch on the Queue tab.
    #: Deliberately forgotten at the end of every run - see SESSION_ONLY.
    "close_when_queue_empty": False,

    # --- Folders ---
    #: Relative to EasyAI's own folder, so a copied or moved EasyAI keeps
    #: using the folders beside it. A full path chosen in Settings is kept.
    "workflow_dir": "workflows",
    "output_dir": "output",

    # --- Generation defaults ---
    "default_ratio": "2:3",
    "lock_seed": False,
    #: Last seed used, per tab, so locking in one mode cannot inherit
    #: the number another mode happened to leave behind.
    "locked_seeds": {},
    #: A different model of the same family, per workflow name. Only ever a
    #: value the engine offered; the workflow file itself is never rewritten,
    #: so it can still be shared or re-added unchanged.
    "model_choice": {},
    #: The optional LoRA picked per workflow: {name: {"file": ..., "strength": ...}}.
    "lora_choice": {},
    "batch_count": 1,
    "use_prompt_enhancer": True,
    #: Output pixel budget in megapixels (0.5 - 2.0), used when a workflow
    #: does not carry one of its own. A workflow's own value always wins.
    "image_megapixels": 4.0,
    "video_megapixels": 0.5,
    #: Above these, warn about memory. Video is lower because the cost is
    #: paid per frame: 2 megapixels x 15 seconds is a very different job.
    "image_megapixels_warn": 16.0,
    "video_megapixels_warn": 1.0,

    # --- video length, in seconds ---
    "video_length_default": 5,
    "video_length_min": 2,
    "video_length_max": 15,
    #: Above this, warn that the card may run out of memory. Roughly where a
    #: 16 GB card starts to struggle with a 22B video model at 1 megapixel.
    "video_length_warn": 8,

    # --- UI ---
    "language": "en",
    "theme": "dark",
    "window_geometry": "",
    "first_run_done": False,
}

SETTINGS_PATH = ROOT / "settings.json"

#: The settings that say which ComfyUI to use. They always come from EasyAI.
ENGINE_KEYS = ("comfyui_dir", "comfyui_launcher", "comfyui_server")

#: Folder settings that default to a folder beside EasyAI.
FOLDER_KEYS = ("workflow_dir", "output_dir")

#: Settings that are always back to their default at the next start, however
#: they were left.
#:
#: "Close EasyAI when the queue is empty" means "I am walking away from the
#: batch I have just lined up". Remembered, it becomes something else
#: entirely: every future run of EasyAI closes itself the moment one job
#: finishes, with no message and no clue why - which is exactly what it did
#: after a prompt-enhancer job that took a few seconds.
SESSION_ONLY = ("close_when_queue_empty",)


class Config:
    """Dict-backed settings with defaults, disk persistence and attribute-free access."""

    def __init__(self, path: Path | str = SETTINGS_PATH):
        self.path = Path(path)
        self.data = dict(DEFAULTS)
        #: EasyAI's settings.json when the ComfyUI details came from it.
        self.engine_source: Path | None = None
        self.load()

    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                stored = json.load(f)
            if isinstance(stored, dict):
                # Merge rather than replace: unknown keys are kept, missing keys
                # fall back to the shipped default.
                self.data.update(stored)
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, OSError) as e:
            print(f"[config] could not read {self.path}: {e} - using defaults")

        # Whatever an older settings.json says, a walk-away choice starts off.
        for key in SESSION_ONLY:
            self.data[key] = DEFAULTS[key]

        self._follow_easyai()
        self._repair_moved_folders()

    def _follow_easyai(self) -> None:
        """Use EasyAI's ComfyUI, as EasyAI's own settings describe it.

        Every start, not only the first: the two programs share one ComfyUI,
        and a copy taken once goes stale the moment EasyAI is pointed at a new
        ComfyUI - this program then starts a different, older one. Read-only:
        EasyAI's settings file is never written to. Without it (EasyAI not
        found) our own saved values are used.
        """
        try:
            with open(SIBLING_SETTINGS, "r", encoding="utf-8-sig") as f:
                other = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(other, dict) or not other.get("comfyui_dir"):
            return
        for key in ENGINE_KEYS:
            if other.get(key):
                self.data[key] = other[key]
        self.engine_source = Path(SIBLING_SETTINGS)
        # EasyAI already confirmed where ComfyUI is; no welcome needed.
        self.data["first_run_done"] = True

    def _repair_moved_folders(self) -> None:
        """Undo full paths left behind by a copy of EasyAI that has since moved.

        Older versions saved these folders as full paths. Move the EasyAI
        folder - from Desktop\\download to another drive, say - and it went on
        saving every result into the old folder's output\\image, where nobody
        looks. A path that is plainly another EasyAI folder's own "output" or
        "workflows" is put back to the one beside this EasyAI. Anything else
        was chosen in Settings, and is kept exactly.
        """
        for key in FOLDER_KEYS:
            value = str(self.data.get(key) or "")
            path = Path(value)
            if not value or not path.is_absolute():
                continue
            default = DEFAULTS[key]
            if path == ROOT / default:
                self.data[key] = default
                continue
            parent = path.parent
            # Moving EasyAI takes EasyAI.exe with it, leaving only the output
            # folder it kept re-creating - so the folder's name counts too.
            is_another_easyai = (not parent.exists()
                                 or parent.name.lower().startswith("easyai")
                                 or (parent / "EasyAI.exe").is_file()
                                 or (parent / "EasyAI.py").is_file())
            if path.name.lower() == default and parent != ROOT and is_another_easyai:
                print(f"[config] {key} pointed at another EasyAI folder ({value}) - "
                      f"using the one beside this EasyAI")
                self.data[key] = default

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[config] could not write {self.path}: {e}")

    # -- convenience -------------------------------------------------------
    def get(self, key: str, default=None):
        return self.data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value) -> None:
        self.data[key] = value

    def __getitem__(self, key: str):
        return self.get(key)

    def __setitem__(self, key: str, value) -> None:
        self.set(key, value)

    # -- derived paths -----------------------------------------------------
    @property
    def server(self) -> str:
        return str(self.get("comfyui_server", "127.0.0.1:8188")).strip().rstrip("/")

    @property
    def base_url(self) -> str:
        return f"http://{self.server}"

    def folder(self, key: str) -> Path:
        """A folder setting as a real path: relative ones sit beside EasyAI."""
        path = Path(str(self.get(key) or DEFAULTS[key]))
        return path if path.is_absolute() else ROOT / path

    def set_folder(self, key: str, value: str | Path) -> None:
        """Store a folder, keeping it relative when it is inside EasyAI's own
        folder - so the whole folder can still be moved."""
        path = Path(value)
        try:
            self.set(key, str(path.relative_to(ROOT)) if path.is_absolute() else str(path))
        except ValueError:
            self.set(key, str(path))

    def workflow_dir(self, mode: str | None = None) -> Path:
        d = self.folder("workflow_dir")
        return d / mode if mode else d

    def output_dir(self, mode: str | None = None) -> Path:
        d = self.folder("output_dir")
        return d / mode if mode else d

    def comfyui_launcher_path(self) -> Path:
        return Path(self.get("comfyui_dir")) / self.get("comfyui_launcher")


def ensure_folders(cfg: Config) -> None:
    """Create the workflow and output trees so the user has somewhere to drop
    files, and put the workflows that shipped inside the exe in place."""
    from app.modes import MODE_ORDER

    for mode in MODE_ORDER:
        cfg.workflow_dir(mode).mkdir(parents=True, exist_ok=True)
        cfg.output_dir(mode).mkdir(parents=True, exist_ok=True)
    copy_shipped_workflows(cfg.workflow_dir())


#: Every manifest any version of the program has shipped, by fingerprint -
#: written by tools/prepare_workflows.py, next to the workflow folders.
SHIPPED_MANIFESTS = "shipped-manifests.json"


def manifest_fingerprint(data: bytes) -> str:
    """A manifest file's fingerprint, the same whichever line endings it has."""
    import hashlib
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def shipped_manifests(shipped: Path) -> set[str]:
    try:
        return set(json.loads((Path(shipped) / SHIPPED_MANIFESTS).read_text("utf-8")))
    except (OSError, ValueError, TypeError):
        return set()


def copy_shipped_workflows(target: Path, shipped: Path | None = None) -> int:
    """Copy the H3 workflows that came inside the program to where it reads them.

    Copied every start, as Setup does: they are the program's own files, and a
    newer exe brings fixed ones. A manifest is replaced only while it is still
    exactly one this program shipped (SHIPPED_MANIFESTS lists them all), so a
    newer graph never runs with an older manifest, and one the user changed in
    Set up... is kept. Returns how many files were written.
    """
    from app.paths import resource_dir

    shipped = shipped or resource_dir() / "workflows"
    try:
        if not shipped.is_dir() or shipped.resolve() == Path(target).resolve():
            return 0
    except OSError:
        return 0
    untouched = shipped_manifests(shipped)
    written = 0
    for source in shipped.rglob("*"):
        if not source.is_file() or source.name == SHIPPED_MANIFESTS:
            continue
        destination = Path(target) / source.relative_to(shipped)
        if source.name.endswith(".manifest.json") and destination.exists():
            try:
                if manifest_fingerprint(destination.read_bytes()) not in untouched:
                    continue        # changed in Set up...: the user's now
            except OSError:
                continue
        data = source.read_bytes()
        try:
            if destination.is_file() and destination.read_bytes() == data:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            written += 1
        except OSError as e:
            print(f"[config] could not copy {source.name}: {e}")
    return written
