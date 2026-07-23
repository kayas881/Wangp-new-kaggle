# WanGP on Kaggle — Run AI Video, Image & Audio Models on Free T4 GPUs

Run the latest **WanGP** (formerly Wan2GP) on Kaggle using its free GPU runtime.

This notebook installs WanGP, launches its Gradio WebUI with a public link, and redirects large downloaded models to Kaggle's temporary storage so your normal working directory stays clean.

> [!IMPORTANT]
> This notebook is designed for Kaggle's **NVIDIA T4 GPU** environment. Kaggle sessions are temporary, so downloaded model files will disappear after the runtime ends.

![WanGP WebUI](screenshots/wangp-ui.png)

---

## What is WanGP?

[WanGP](https://github.com/deepbeepmeep/Wan2GP) is an open-source, local-first WebUI for generative AI. It brings multiple open models together in one interface for video, image, audio, and text-to-speech creation.

It is made for people with limited GPU VRAM. Depending on the model and quantization format, some workloads can run with approximately **6 GB of VRAM**, while Kaggle's T4 has **16 GB VRAM**.  

---

## What You Can Create

| Area | Things you can do |
|---|---|
| **Text to Video** | Generate short videos from a text prompt |
| **Image to Video** | Animate a starting image into a video |
| **Video to Video** | Restyle, transform, or enhance an existing video |
| **Character Animation** | Use a reference/start image and a control video to animate a character |
| **Image Generation** | Create images from text using supported image models |
| **Image Inpainting** | Upload an image, mask an area, and add, remove, or replace objects/people |
| **Image Outpainting** | Expand an image beyond its original borders |
| **Upscaling** | Improve image/video resolution with spatial and temporal upscalers |
| **Audio Generation** | Generate sound effects, music, or video audio with supported models |
| **Text to Speech** | Generate spoken audio with supported TTS models |
| **LoRAs and Finetunes** | Apply compatible LoRAs and add supported custom model checkpoints |
| **Batch / Queue Jobs** | Queue generations and process them one after another |
| **API / MCP** | Integrate WanGP generation features into your own apps and AI agents |

WanGP supports model families including **Wan 2.1/2.2**, **LTX-2**, **Hunyuan Video**, **Qwen Image**, **Flux**, **Krea2**, **HiDream**, and multiple audio/TTS models. Available models and options can change as the upstream project is updated.  

---

## What’s New in WanGP

WanGP has expanded far beyond its original Wan video-generation workflow:

- **Multi-modal workspace:** Video, image, audio, and TTS workflows in one WebUI
- **Low-VRAM support:** Model offloading, quantized checkpoint formats, and hardware-aware setup help run selected workloads on constrained GPUs
- **Quantized model support:** Options can include formats such as int8, FP8, GGUF, NVFP4, and Nunchaku, depending on model support
- **Modern video models:** Wan 2.1/2.2, LTX-2, Hunyuan Video, LongCat, MagiHuman, and derived/finetuned models
- **Modern image models:** Qwen Image, Flux, Krea2, Z-Image, HiDream, and Ideogram-related workflows
- **Creation tools:** Mask editor, background removal, pose/depth/flow extraction, media galleries, prompt helpers, and output reuse
- **Upscaling and post-processing:** RIFE / temporal upscaling, FlashVSR, Lanczos, spatial upscaling, and audio remuxing
- **LoRA and finetune support:** Apply custom styles and compatible model variants
- **Queues and headless processing:** Prepare multiple jobs in the UI and process saved queues
- **API and MCP support:** Connect WanGP to external programs and AI-agent workflows

> [!NOTE]
> WanGP changes frequently. This notebook runs `git fetch` and `git reset --hard origin/main` to retrieve the latest upstream source when re-run.

---

## Why Kaggle?

You do **not** need to own a powerful local GPU to experiment with these models.

Kaggle can provide a **T4 x2** runtime. Each T4 has **16 GB VRAM**, which is enough for many low-VRAM/quantized WanGP workflows.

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

Open that link in your browser.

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
- **Notebook setup:** Kaggle-oriented launcher with temporary checkpoint storage
- **Kaggle:** GPU notebook runtime provider

WanGP is free to run locally under its project license. Follow the licenses and acceptable-use terms for WanGP, Kaggle, and every model you download.

---

## Useful Links

- [WanGP Official Repository](https://github.com/deepbeepmeep/Wan2GP)
- [WanGP Documentation](https://github.com/deepbeepmeep/Wan2GP/tree/main/docs)
- [WanGP Changelog](https://github.com/deepbeepmeep/Wan2GP/blob/main/docs/CHANGELOG.md)
- [WanGP Discord Community](https://discord.gg/g7efUW9jGV)