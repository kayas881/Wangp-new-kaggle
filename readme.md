# WanGP on Kaggle — Run AI Video, Image & Audio Models on Free T4 GPUs

I adapted the [original Kaggle notebook](https://github.com/kayas881/WanGP-Kaggle) so I could experiment with WanGP on a T4 when my own hardware could not keep up. WanGP (formerly Wan2GP), the interface, and the generation models come from their upstream projects.

This notebook installs WanGP, launches its Gradio WebUI with a public link, and redirects large downloaded models to Kaggle's temporary storage so your normal working directory stays clean.

> [!IMPORTANT]
> This notebook is designed for Kaggle's **NVIDIA T4 GPU** environment. Kaggle sessions are temporary, so downloaded model files will disappear after the runtime ends.

![WanGP WebUI](screenshots/wangp-ui.png)

---

## What is WanGP?

[WanGP](https://github.com/deepbeepmeep/Wan2GP) is an open-source, local-first WebUI for generative AI. It brings multiple open models together in one interface for video, image, audio, and text-to-speech creation.

WanGP brings video, image, audio, and speech workflows into one interface. The upstream model list changes over time. A workflow’s memory needs depend on its checkpoint, quantization, resolution, and duration. The [upstream documentation](https://github.com/deepbeepmeep/Wan2GP/tree/main/docs) is the place to check current model support.

The [notebook](wangpp.ipynb) installs a CUDA 12.6 PyTorch 2.6.0 stack and SageAttention 1.0.6, then installs upstream requirements and launches with profile 4 and SDPA. On rerun the first cell fetches and hard-resets the notebook’s Wan2GP clone to `origin/main`. Record the fetched revision and package versions when comparing sessions. Save any local upstream edits before running that cell again.

The checked-in July 2026 notebook output records a successful Gradio launch. That run shows the interface starting. It leaves current upstream compatibility and individual model runs open.

## Why Kaggle?

You do **not** need to own a powerful local GPU to experiment with these models.

Choose a Kaggle T4 runtime if one is available. A T4 is a 16 GB-class card. Usable memory depends on the runtime and model.

### Important: 2x T4 is not 32 GB VRAM

Kaggle gives two *separate* GPUs:

```text
GPU 0: NVIDIA T4 → 16 GB VRAM
GPU 1: NVIDIA T4 → 16 GB VRAM
```

They do **not** automatically combine into one 32 GB GPU for a single model/generation.

In this notebook, WanGP runs on one T4. The second GPU could theoretically be used for a separate independent process, but it will not make a model that needs more than 16 GB fit into one normal generation job.

---

## Storage Hack: Put Heavy Models in `/kaggle/tmp`

Large model checkpoints can consume many GB. This notebook automatically redirects WanGP’s `ckpts` folder to Kaggle temporary storage:

```text
WanGP expected path:
    /kaggle/working/Wan2GP/ckpts

Actually stored at:
    /kaggle/tmp/WanGP/ckpts
```

It achieves this through a symbolic link:

```text
/kaggle/working/Wan2GP/ckpts
        ↓
/kaggle/tmp/WanGP/ckpts
```

If a real `ckpts` directory already exists at the upstream path, the launch cell removes it before creating the link. Copy any files you want to keep out of that directory before rerunning the cell on an existing workspace.

### What goes where?

| Data | Location | Survives session end? |
|---|---|---|
| Downloaded models / checkpoints / LoRAs | `/kaggle/tmp/WanGP/ckpts` | No |
| Generated images and videos | `/kaggle/working/Wan2GP/outputs` | Save or download them before session ends |
| WanGP code | `/kaggle/working/Wan2GP` | No, unless notebook output/version is saved |

### Why use temporary storage?

- Keeps large checkpoints out of the notebook working directory
- Lets you experiment with large models without manually moving files
- WanGP sees a normal `ckpts` folder and can download models automatically
- No need to create folders or symlinks manually

### Trade-off

When the Kaggle runtime stops or resets, `/kaggle/tmp` is cleared.

This means you must download models again in a fresh session. Always download or save important outputs before ending the session.

---

## How to Use This Notebook

### 1. Enable GPU

In Kaggle Notebook settings:

1. Open **Settings**
2. Set **Accelerator** to **GPU**
3. Choose **T4 x2**, if available
4. Turn **Internet** on, because the notebook must clone WanGP and download models

### 2. Run Cells in Order

Run the cells from top to bottom:

1. **System dependencies and clone** — installs FFmpeg and downloads/updates WanGP
2. **Python dependencies** — installs PyTorch, SageAttention, and WanGP packages
3. **Temporary-storage setup and launch** — redirects checkpoints to `/kaggle/tmp` and starts the Gradio WebUI

The first run can take several minutes because packages must be installed.

### 3. Open the Gradio Link

The last cell prints a public URL that looks like:

```text
https://xxxxxxxx.gradio.live
```

Open the link in your browser. The share URL exposes the active interface while the notebook is running. Use material you are comfortable processing in that session.

![Example public Gradio link](screenshots/gradio-link.png)

### 4. Pick a Model

At the top of WanGP:

1. Choose a model family, such as **Wan**, **LTX**, **Qwen**, or **Flux**
2. Pick a specific model/finetune from the next dropdown
3. Configure resolution, duration, steps, and other controls
4. Write a prompt
5. Click **Generate**

If a required official model is missing, WanGP should offer to download it into the redirected `ckpts` directory.

![Selecting a model](screenshots/model-selection.png)

---

## First Generation Tips

For your first test, use conservative settings:

| Setting | Suggested first value |
|---|---|
| GPU profile | `4` |
| Attention | `sdpa` |
| Resolution | 480p |
| Number of outputs | 1 |
| Steps | 20–30 |
| Duration | Short clip first |
| Prompt enhancer | Disabled initially |

Start small, confirm the model works, then increase resolution, frame count, steps, or duration.

> [!TIP]
> Use a smaller or quantized checkpoint first. Very large models can still be slow or exceed a single T4’s 16 GB VRAM.

---

## Image Editing / Inpainting

To edit an existing image:

1. Open **Media Generator**
2. Select an image-capable model
3. Switch from **Text to Image** to **Image Inpainting**
4. Upload your image
5. Paint a mask over the region you want to modify
6. Write a clear prompt describing the replacement/addition
7. Generate one image first

Example prompt:

```text
A person wearing a black hoodie and jeans standing beside the existing subject,
matching the original camera angle, lighting, shadows, perspective,
realistic photo, natural proportions
```

> [!TIP]
> The mask is important. Leave enough masked space for the entire new object/person and a small margin for natural blending.

![Image inpainting workflow](screenshots/inpainting-workflow.png)

---

## Downloading Your Outputs

Generated files are stored here:

```text
/kaggle/working/Wan2GP/outputs
```

Before the runtime ends:

- Download the files from Kaggle’s file panel, or
- Save a Kaggle notebook version/output, if appropriate

Do **not** rerun a cell that deletes the `outputs` directory unless you intentionally want to erase previous generations.

---

## Troubleshooting

### CUDA out of memory

- Lower resolution or duration
- Generate one output at a time
- Use fewer inference steps
- Use a smaller, lower-bit, or quantized model
- Start at 480p
- Restart the session if VRAM remains occupied after a failed run

### Model download fails

- Confirm Kaggle **Internet** is enabled
- Confirm the notebook is still running
- Retry from the model UI
- Check available disk space
- Restart the runtime only if needed; temporary model files may be lost

### Gradio link does not open

- Wait until the final cell fully prints the `gradio.live` URL
- Keep the Kaggle cell running; stopping it also stops WanGP
- Re-run only the launch cell if the UI server stopped

### I cannot find my model files

They are intentionally stored here:

```text
/kaggle/tmp/WanGP/ckpts
```

The normal WanGP path is only a symlink:

```text
/kaggle/working/Wan2GP/ckpts
```

---

## Credits

- **WanGP / Wan2GP:** [DeepBeepMeep](https://github.com/deepbeepmeep/Wan2GP)
- **Notebook adaptation:** Ayan Salmani · Kaggle setup, T4 dependency choices and temporary checkpoint storage
- **Kaggle:** GPU notebook runtime provider

WanGP is free to run locally under its project license. Follow the licenses and acceptable-use terms for WanGP, Kaggle, and every model you download.

---

## Useful Links

- [WanGP Official Repository](https://github.com/deepbeepmeep/Wan2GP)
- [WanGP Documentation](https://github.com/deepbeepmeep/Wan2GP/tree/main/docs)
- [WanGP Changelog](https://github.com/deepbeepmeep/Wan2GP/blob/main/docs/CHANGELOG.md)
- [WanGP Discord Community](https://discord.gg/g7efUW9jGV)