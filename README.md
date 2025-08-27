# Qwen Image Edit — Full Project (Final Themed Release)

## Overview

This repository contains a **locally running desktop application** built with **PyQt5** that wraps around the **Qwen Image Edit model** (via Hugging Face Diffusers). Its purpose is to provide a friendly, themed interface where you can load, paste, or drag-and-drop an image, enter editing instructions in plain English, and receive an AI-generated modified output image.

Unlike raw command-line scripts or notebooks, this project is designed to feel like a **self-contained desktop tool**, with attention paid to usability, stability, and aesthetics:

- **Color Themed UI**: Purple background (`#4f284d`) with muted violet text fields (`#7C7599`) and high-contrast light text (`#F3EFF6`).
- **Full PyQt Interface**: Supports drag-and-drop, clipboard paste, direct URL fetching, and file dialogs.
- **One-click Launch**: Windows batch files handle environment setup, dependency installation, and app startup.

This package is particularly tailored for machines with **10 GB GPU VRAM** (e.g., RTX 3080 class), but it includes features to run on **CPU fallback** if GPU memory is insufficient.

---

## Features

### User Interface (PyQt5)
- **Image Input Options**:
  - Open from file (JPG, PNG, BMP, WEBP, GIF).
  - Paste directly from clipboard.
  - Drag and drop images into the app.
  - Fetch from a direct image URL.
- **Editing Controls**:
  - Instruction prompt (free-form text).
  - Optional negative prompt.
  - Adjustable steps, seed, CFG scale, and max image side length.
  - Toggleable options for CPU offloading, Lightning LoRA, and module pinning.
- **Output**:
  - Preview window for AI-edited result.
  - Save button to export edited images to `outputs/`.
  - Open output folder button for convenience.
- **Logs**:
  - Real-time log pane inside the UI for transparency (resize info, pipeline status, errors).

### Theming
- **Custom QSS stylesheet** ensures consistent colors and styling across:
  - Main window
  - Input fields
  - Buttons
  - Preview areas
- Designed to provide both a **professional look** and **readable contrast**.

### Backend (Qwen Pipeline)
- Uses Hugging Face **Diffusers** with the official **Qwen Image Edit model**.
- Optional **Lightning LoRA weights** for fast 8-step inference.
- Memory-saving features:
  - VAE slicing and tiling.
  - Attention slicing.
  - Sequential CPU offload.
- Built-in **downscaling safeguard**: prevents accidental oversized input images from blowing past VRAM limits.

### Deployment & Launching
- **`start_windows.bat`**:
  - Creates and activates a virtual environment (`.venv`).
  - Installs PyTorch with CUDA 12.1 support.
  - Installs project dependencies from `requirements.txt`.
  - Uninstalls `xformers` (to avoid DLL errors).
  - Launches the app.
- **`start_windows_debug.bat`**:
  - Same as above but saves logs in `logs/run_*.log`.
  - Useful for troubleshooting crashes or model errors.
- Both batch files contain a **banner and reference link** to the original ChatGPT conversation for context continuity.

---

## Requirements

- **Operating System**: Windows 10 or 11 (tested).
- **Python**: 3.10+ (64-bit).
- **GPU**: NVIDIA GPU with ~10 GB VRAM recommended.
  - Works on CPU (much slower).
  - MPS acceleration available on macOS if needed.
- **RAM**: 16 GB+ recommended (64 GB tested).
- **Dependencies**:
  - See `requirements.txt` (PyQt5, Pillow, Transformers, Accelerate, Diffusers, etc.).
  - Batch files will automatically handle installation.

---

## Usage Guide

1. **Download and unzip** the project into a folder, e.g. `D:\ai\Qwen_Image_Edit_Full_Project`.
2. **Run the launcher**:
   - Double-click `start_windows.bat` for normal usage.
   - Use `start_windows_debug.bat` if you want logs saved.
3. **Load an image** (Open, Paste, Drag/Drop, or URL).
4. **Enter instructions** in the "Edit Instruction" box.
5. **Adjust settings** (Steps, CFG scale, Seed, Max Side, toggles).
   - For low VRAM: keep **Steps = 8**, **Max Side = 512–768**, **LoRA ON**, **Pin to CPU ON**.
6. **Click "Edit"**.
7. **Preview & Save** the output image.

---

## Troubleshooting

- **CUDA OOM (Out of Memory)**:
  - Lower `Max Side` to 768 or 512.
  - Keep Lightning LoRA ON (forces 8 steps).
  - Enable CPU offloading.
- **Windows Terminal colors not showing**:
  - The `color` command only applies in classic `cmd.exe`. The PyQt window itself is themed and unaffected.
- **"DLL load failed" with xformers**:
  - This project explicitly uninstalls xformers to avoid this.
- **No image preview**:
  - Ensure Pillow ≥ 10.3 is installed.
  - Batch files enforce correct version.

---

## Project Integrity

This release was generated with care to ensure reproducibility.  
- All code is self-contained.
- No reliance on `ImageQt` (PIL converters implemented directly).
- The batch files set consistent environment variables (`HF_HOME`, `TORCH_HOME`, etc.) to prevent cache cluttering.

---

## Future Enhancements

- Alternate color themes (dark gray, teal, etc.).
- Toolbar with quick actions.
- Multi-image batch editing.
- PowerShell-based launcher with true hex color support.

---

## License & Attribution

- Model: **Qwen Image Edit** via Hugging Face (Qwen/Qwen-Image-Edit).
- Lightning LoRA: **lightx2v** contributors.
- Wrapper code and PyQt UI: This project bundle (you, with AI assistance).
- For private/local use. Not intended as a distributed commercial product without further testing.
