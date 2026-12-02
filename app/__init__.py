"""EasyAI - H3 Image: EasyAI's front end for the MiniMax H3 Image workflows.

A sibling of EasyAI, installed into EasyAI's own folder and running on the
ComfyUI that EasyAI set up. Everything that names the product reads it from
here, so a rename is one edit.
"""

__version__ = "1.0.1"

#: The product's name, as shown in titles, dialogs and the About box.
APP_NAME = "EasyAI - H3 Image"

#: How the version is shown - in every window title, the About box and the
#: .exe files' Properties.
VERSION_LABEL = f"v{__version__}"

#: The ComfyUI the H3 Image workflows are built for: the one EasyAI installs.
#: MiniMaxH3ImageConditioning and TextGenerateV2 are core nodes from 0.45.0.
COMFYUI_VERSION = "0.45.0"


def version_tuple(text: str) -> tuple[int, ...]:
    """"0.45.0" -> (0, 45, 0); anything unreadable -> ()."""
    parts = []
    for piece in str(text).strip().lstrip("v").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)
