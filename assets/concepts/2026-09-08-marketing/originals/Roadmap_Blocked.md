# AlphaCut — Blocked Roadmap Items

Items moved here from `ROADMAP.md` because they require external dependencies,
hardware, or significant research that cannot be completed autonomously.

## Blocked — External Dependencies

- [ ] Multi-GPU support
  **Blocker:** Requires multi-GPU hardware to implement and verify ONNX Runtime
  multi-device session splitting. Current code supports `gpu_device` for selecting
  a single GPU, but distributing inference across multiple GPUs needs testing on
  actual hardware.

- [ ] Virtual camera output via `pyvirtualcam` for OBS and video calls
  **Blocker:** Requires platform-specific virtual camera drivers (OBS Virtual
  Camera on Windows, v4l2loopback on Linux). Cannot test without the driver
  installed.

## Blocked — Architecture Change Required

- [ ] Streaming frame pipeline (eliminate temp BMP extraction)
  **Blocker:** Requires fundamental rearchitecture of ProcessingWorker to replace
  extract-all-frames-to-disk with FFmpeg stdin/stdout pipe streaming. Current
  pipeline depends on frame count foreknowledge, resume from disk, and random
  access to saved frames. Affects resume, progress tracking, and cancellation
  semantics. Large scope (L complexity).

## Blocked — Dependency Required

- [ ] EXR image sequence output for VFX workflows
  **Blocker:** Pillow cannot write EXR files (read-only via libOpenEXR).
  Writing EXR requires either the `OpenEXR` PyPI package (C extension
  needing build tools, platform-specific compilation) or `imageio[freeimage]`.
  Both add non-trivial build dependencies that complicate PyInstaller packaging.
  Needs evaluation of which EXR writing library is most portable.

## Blocked — Model Integration Work

- [ ] Add MODNet model to registry
  **Blocker:** MODNet uses different preprocessing than existing models: 512px
  shortest-edge resize with 32px divisibility padding, 1/255 rescale then
  mean/std 0.5/0.5. AlphaCut's current predict_mask() normalizes by
  `max(np.max(a))` which is incompatible. Needs preprocessing pipeline
  refactor to support per-model normalization modes.

## Blocked — Research Required

- [ ] RVM temporal-coherent model path for live/interview footage
  **Blocker:** Requires sourcing a Robust Video Matting ONNX model and
  implementing its distinct recurrent inference architecture (hidden state
  between frames). Not a drop-in replacement for existing U2Net/BiRefNet models.

- [ ] Interactive refine-mask brush with one-frame corrections propagated across adjacent frames
  **Blocker:** Requires research into temporal mask propagation algorithms
  (e.g., video object segmentation, mask tracking). Significant architectural
  addition beyond the current per-frame mask edit system.

- [ ] Optical-flow mask propagation when frame skipping
  **Blocker:** Requires OpenCV dependency for optical flow computation
  (Farneback/Lucas-Kanade) and research into warp-based mask interpolation.
  Currently frame-skip reuses the last mask unchanged.

- [ ] ONNX plus NCNN Vulkan dual backend for Apple Silicon and AMD users
  **Blocker:** Requires ncnn Python bindings + Vulkan SDK. Massive scope change
  to support a second inference backend alongside ONNX Runtime.
