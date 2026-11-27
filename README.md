# EasyAI - H3 Image

EasyAI for the **MiniMax H3 Image** workflows. It is a sibling of EasyAI, built from
EasyAI's own code, so it looks and works the same way: the same tabs, the queue, the
results gallery and the **Read a prompt** tab. It runs on the ComfyUI that EasyAI
installed (made for **ComfyUI 0.45.0**).

## Installing

1. Install EasyAI first.
2. Run **EasyAI - H3 Image Setup.exe**. It asks where EasyAI is (the folder holding
   `EasyAI.exe`), and then:
   - puts `EasyAI - H3 Image.exe` and the setup itself beside `EasyAI.exe`;
   - keeps its own settings, workflows and pictures in an `EasyAI - H3 Image\`
     subfolder, so EasyAI's own files are never touched;
   - reads EasyAI's `settings.json` to find ComfyUI, without ever writing to it;
   - installs the one add-on it needs (ComfyUI-KJNodes 1.5.1, for Outpainting);
   - downloads the models you tick, into EasyAI's ComfyUI.

```
<EasyAI folder>\
    EasyAI.exe                     EasyAI's own
    settings.json                  EasyAI's own, only ever read
    EasyAI - H3 Image.exe
    EasyAI - H3 Image Setup.exe
    EasyAI - H3 Image\
        settings.json
        workflows\image\           the 8 H3 workflows
        output\
```

## Models

All of them go in a `minimax h3\` subfolder of the matching ComfyUI models folder.
Files that are already there are never downloaded again.

| Group | File | Folder | Size |
|---|---|---|---|
| MiniMax H3 Image (on by default) | `minimax_h3_image_pruned_int8_convrot` | diffusion_models | 21.0 GB |
| | `qwen3vl_32b_minimax_h3_int8_convrot` | text_encoders | 27.1 GB |
| | `minimax_h3_image_vae_fp16` | vae | 1.2 GB |
| Prompt helper (on by default) | `qwen3.5_9b_w4a8_gptq` | text_encoders | 7.3 GB |
| Uncensored (off by default) | `qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot` | text_encoders | 26.4 GB |

## Workflows

| Workflow | What it does |
|---|---|
| Text to Image | Type what you want. |
| Text to Image Uncensored | The same, with the uncensored text encoder. |
| Edit | Change a picture; refer to it as `<picture 1>`. |
| Photo Repair | Restore an old or damaged photo. |
| Enlargement | Enlarge and restore a photo to a chosen size. |
| Outpainting | Pad a picture to a new shape and fill in the border. |
| 10 Reference Photos | Up to ten pictures, named `<Picture 1>` … `<Picture 10>`. |
| Layout Edit (boxes) | Draw boxes to say what goes where (see below). |

### Layout Edit: boxes, the MOSS Image way

The original bbox workflow drew its boxes in a ComfyUI canvas node from a pack that
cannot be installed reliably. Here, as for MOSS Image in EasyAI, the boxes are drawn
in EasyAI's own box editor (**Draw boxes…**). When the job runs, EasyAI:

- draws the numbered, coloured boxes onto the scene picture (or onto a plain canvas
  when there is no scene) and sends that as `<Picture 1>`;
- writes the layout as words in front of your prompt, one line per box, with its
  colour, place and exact position.

Say what goes in each box, naming the reference pictures: "picture 2 a man lying on
the sofa". Up to two references (Pictures 2 and 3) and the clean scene (Picture 4)
can be attached. **Read a prompt** gives the boxes back from a finished picture.

## Changes to the source workflows

`tools/prepare_workflows.py` builds `workflows/image/` from the API exports in
`MiniMax H3 Image workflow/`, deterministically. Run it again after re-exporting a
workflow. Besides writing each manifest by hand (EasyAI's auto-detection takes the
prompt helper's system prompt for the user's prompt in these graphs), it:

- replaces the pysssss MathExpression size calculations with ComfyUI core nodes
  doing the same thing. The source counted a megapixel as 1,000,000 pixels and the
  core nodes count 1024 × 1024, so the values are converted: 50 → 47.7, 8 → 7.6;
- drives every prompt-helper switch from an on/off node, which the
  "AI wording helper" box sets. Outpainting always runs its helper, as its note says;
- saves Enlargement with core SaveImage (PNG with its prompt inside) instead of a
  metadata-free JPEG, so Read a prompt works on it;
- puts back the 10-reference workflow's pictures 3–10 (bypassed in the editor, so
  dropped from the export) as optional slots, and replaces its draft/16 MP switch
  with EasyAI's detail control;
- clears the author's own picture filenames.

## Building

```
python -m pytest tests          # the tests
"Build EXE.bat"                 # dist\EasyAI - H3 Image.exe, then the Setup that carries it
python tools/make_release.py    # the release folder and zip
```

Running from source: `EasyAIH3.bat` (the program) and `EasyAIH3Setup.bat` (Setup). From
source, the program borrows ComfyUI's location from `D:\Programming\EasyAI\settings.json`
on its first run.
