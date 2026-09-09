# Changelog

All notable changes to AlphaCut will be documented in this file.

## [v1.6.13] - 2026-06-30

### Added
- CLI watch-folder mode polls a local directory, waits for stable media files, and processes arrivals through the existing CLI pipeline.
- Watch mode supports saved GUI preset names or standalone JSON preset files, persistent processed-file state, retry delays, one-shot execution, and JSON status events.
- CPU and CUDA Docker images now expose `/watch` and `/output` volumes for containerized watch-folder automation.

### Changed
- Version bumped to `1.6.13` across app, README, and Windows installer metadata.

---

## [v1.6.12] - 2026-06-30

### Added
- Preview now computes mask quality metrics for foreground coverage, transparent coverage, transition area, edge density, and jitter risk.
- Preview panel now shows a compact mask-quality summary and warning count; full actionable warning details are logged and exposed in the tooltip.
- Regression tests cover mask-quality metric thresholds and the preview worker/UI signal contract.

### Changed
- Version bumped to `1.6.12` across app, README, and Windows installer metadata.

---

## [v1.6.11] - 2026-06-30

### Fixed
- `models.json` now loads as UTF-8 on Windows, preventing mojibake in model labels.
- Main window layout now fits smaller/high-DPI desktop sizes by replacing the fixed left panel with a scroll-contained responsive panel.

### Added
- Visible status cue labels now mirror processing/error/cancelled states so status is not communicated by color alone.
- Keyboard focus order and additional accessible names are pinned for the main workflow controls.
- UI layout/accessibility source tests now guard the responsive scroll panel, status cue, RAM warning text, and focus-order setup.

### Changed
- Version bumped to `1.6.11` across app, README, and Windows installer metadata.

---

## [v1.6.10] - 2026-06-30

### Fixed
- Animated WebP and GIF exports now estimate frame-list RAM before loading all frames and fail closed when the estimate exceeds the safety limit.
- Memory-limit failures now recommend WebM VP9+Alpha, PNG sequences, lower resolution/duration, or the explicit CLI override.

### Added
- CLI flag `--allow-large-animation` allows deliberate animated WebP/GIF exports above the RAM safety estimate.
- `ALPHACUT_ANIMATION_MEMORY_LIMIT_MB` can tune the safety limit for local machines.

### Changed
- Version bumped to `1.6.10` across app, README, and Windows installer metadata.

---

## [v1.6.9] - 2026-06-30

### Added
- CPU, CUDA, DirectML, and macOS CoreML install profile files for GUI and headless CLI environments.
- Runtime provider diagnostics now print at startup, in the About dialog, and through `--runtime-info`.
- GPU Docker builds now install through the CUDA CLI requirements profile instead of uninstalling/replacing the CPU wheel.

### Changed
- README now documents accelerator install profiles and runtime provider verification.
- Version bumped to `1.6.9` across app, README, and Windows installer metadata.

---

## [v1.6.8] - 2026-06-30

### Added
- Windows release packaging script builds the portable executable and Inno Setup installer, optionally signs artifacts when signing is configured, and emits SHA-256 sidecar files plus `dist/SHA256SUMS.txt`.
- Inno Setup can use a configured SignTool entry to sign the setup package and embedded uninstaller.

### Changed
- README now documents the signed/unsigned release build path and checksum outputs.
- Version bumped to `1.6.8` across app, README, and Windows installer metadata.

---

## [v1.6.7] - 2026-06-30

### Fixed
- Batch job rows now show the worker's real error summary instead of collapsing failures to a generic `Error` or `No output produced`.
- Full batch worker error details are logged and stored as the status tooltip for recovery/debugging.

### Changed
- Version bumped to `1.6.7` across app, README, and Windows installer metadata.

---

## [v1.6.6] - 2026-06-30

### Added
- Generated-media CLI integration tests now create tiny image/video fixtures, run the real CLI dispatch with a lightweight fake model, verify output files, validate JSON event order, and cover video encode failure reporting.

### Changed
- Version bumped to `1.6.6` across app, README, and Windows installer metadata.

---

## [v1.6.5] - 2026-06-28

### Changed
- CLI argument parsing now lives in `build_parser()`, which `main()` and parser tests both use to prevent parser drift.
- Parser tests now assert every README CLI-reference flag exists in the real parser.
- Version bumped to `1.6.5` across app, README, and Windows installer metadata.

---

## [v1.6.4] - 2026-06-28

### Fixed
- Pipe mode now launches FFmpeg with stderr discarded so noisy decode diagnostics cannot fill an unread pipe and block raw RGBA output.

### Changed
- Version bumped to `1.6.4` across app, README, and Windows installer metadata.

---

## [v1.6.3] - 2026-06-28

### Fixed
- Model downloads now require pinned SHA-256 hashes from `models.json` and fail closed when cached or freshly downloaded bytes do not match.
- Corrected stale BiRefNet registry URLs for general-lite, matting, and massive release assets.
- Model Manager now shows hash verification state for downloaded and not-yet-downloaded models.

### Changed
- Version bumped to `1.6.3` across app, README, and Windows installer metadata.

---

## [v1.6.2] - 2026-06-28

### Fixed
- Resume progress and WIP frame directories now use a SHA-256-derived stable input-path ID instead of Python's process-salted `hash()`, so interrupted jobs can resume across app restarts.

### Changed
- Version bumped to `1.6.2` across app, README, and Windows installer metadata.

---

## [v1.6.1] - 2026-06-28

### Fixed
- CLI JSON mode now records image/video worker failures, missing inputs, output collisions, unreadable media, model errors, and missing outputs as structured `error` events.
- CLI processing now exits non-zero and emits a terminal `failed` event instead of `complete` whenever any input fails.

### Changed
- Version bumped to `1.6.1` across app, README, and Windows installer metadata.

---

## [v1.6.0] - 2026-06-27

### Added
- Batch image processing for mixed video/image queues with transparent PNG output for image jobs.
- Batch job settings column and context menu for per-job model/format overrides before processing.
- Mask preview modes for compare, original, result, binary mask, gray mask, and red/green overlay views.
- Hardware encoder detection for FFmpeg NVENC/QSV H.264 and HEVC variants in GUI and CLI format choices.
- Quick 10-second preview render workflow before full video processing.
- GPU Docker image variant using NVIDIA CUDA runtime and `onnxruntime-gpu`.

### Fixed
- Hardware encoder CLI formats now pass `run_cli()` validation instead of being rejected after argparse accepts them.
- Settings, preset, locale, model-registry, FFprobe, and thumbnail failures now log diagnostics instead of disappearing silently.

### Changed
- Version bumped to `1.6.0` across app, README, and Windows installer metadata.
- Expanded `locale_template.json` for the main GUI controls, dialogs, preview modes, batch settings, and status/toast strings.

---

## [v1.5.0] - 2026-06-18

### Added
- Model registry JSON, drag-out export, FFmpeg pipe mode, FG+Alpha pair export, i18n scaffold, and batch thumbnail grid.

---

## [v1.4.0] - 2026-06-16

### Added
- **ROI selection** — preview panel can draw a normalized subject region that crops AI inference and zeros the mask outside the selected area.
- **Manual mask painting** — foreground/background brush strokes apply to preview, single export, batch export, and benchmark paths before compositing.
- **Preview mask tools** — Compare, ROI, Paint Keep, Paint Remove, brush-size control, edit summary, and clear action.

### Changed
- Version bumped to `1.4.0` across app, README, installer script, and release workflow metadata.

---

## [v1.3.0] - 2026-06-16

### Added
- **Windows Inno Setup installer** — release builds now compile and publish `AlphaCut-Setup-<version>.exe` alongside the portable Windows executable.
- **Installer packaging script** — `packaging/windows/AlphaCut.iss` installs AlphaCut per user, adds Start Menu shortcuts, includes README/LICENSE files, and offers an optional desktop shortcut.

### Changed
- Version bumped to `1.3.0` across app and README metadata.

---

## [v1.2.0] - 2025-07-27

### Added
- **Animated GIF export** — new `gif_anim` output format; 256-colour palette with binary transparency mask, `disposal=2` for proper background restoration. Optimal for web compatibility and emoji-like short loops.
- **Chroma-key auto-detection** — `detect_chroma_background()` samples 3 video frames, checks corner patches for green/blue dominance, returns detection result with similarity/blend parameters.
- **ChromaDetectWorker** — background thread that runs detection without blocking the GUI; emits result signal on completion.
- **ChromaKeyWorker** — FFmpeg-based chroma-key implementation with real-time progress parsing; supports mp4, webm, prores, matte, png_seq; 10× faster than AI for solid-colour backgrounds.
- **Chroma-key UI** — hidden checkbox `Use chroma-key (faster, better edges)` shown only after detection confirms green/blue screen. Hint label displays detected color.
- **Batch thumbnail previews** — `ThumbnailLoader` extracts 80px thumbnails from batch videos in background; integrated into JobTable as column 0.
- **JobTable redesign** — 5-column table: thumbnail, file, status, progress, output. Thumbnail column displays frame at 0.5s with 48px height.
- **CLI chroma-key support** — `--chroma-key` flag; auto-detection runs in CLI mode; if detected, uses `ChromaKeyWorker` instead of AI.

### Fixed
- Fixed docstring version (was v1.0.1, now v1.2.0).
- Fixed audio exclusion logic to include `gif_anim`.
- Updated all 4 `ext_map` dicts to include `'gif_anim': '.gif'`.
- Updated `estimate_output_size` bpf to include GIF estimate (0.06× px).

### Changed
- Version bumped to `1.2.0` across all files.
- Output formats list: 6 → 7 formats (added GIF).
- Batch job table: 4 → 5 columns (thumbnail column added).
- README updated to document chroma-key fallback feature.

---

## [v1.1.0] - 2025-07-19

### Added
- **Animated WebP export** — new `webp_anim` output format; pure-Python PIL encode, no FFmpeg dependency, RGBA transparency preserved, quality slider maps directly to WebP quality. Best for short loops and web product overlays.
- **SHA-256 model integrity verification** — `_compute_sha256` computes a hash after download and stores a `.sha256` sidecar. On subsequent loads the hash is re-verified; tampered or corrupted models are automatically re-downloaded.
- **requirements.txt** — pinned dependency list for `pip install -r requirements.txt` installs.
- **PyInstaller CI/CD** (`.github/workflows/build.yml`) — `workflow_dispatch`-triggered matrix build for Windows (`.exe`), Linux, and macOS; GitHub Release created automatically with all three artifacts.

### Fixed
- CLI `--format` default corrected from `prores` to `mp4` (matches argparser default).
- CLI `--format` help text now lists all formats including `mp4` and `webp_anim`.
- `_delete_model` now removes the corresponding `.sha256` sidecar alongside the model file.
- Audio track inclusion logic now correctly excludes `webp_anim` (PIL encode has no audio mux).

### Changed
- Version bumped to `1.1.0` across all files.

---

## [v1.0.0] - 2025-07-01

### Added
- Initial release.
- 8 ONNX segmentation models: U2Net variants, ISNet, BiRefNet.
- Output formats: MP4 H.264, WebM VP9+Alpha, ProRes 4444+Alpha, grayscale matte, PNG sequence, green screen composite.
- Pipelined reader/infer/saver threads for higher throughput.
- Frame skip with mask reuse (up to 10× speedup).
- Benchmark mode (10-frame speed estimation).
- Resume interrupted jobs (SHA-256 WIP dirs, progress JSON every 50 frames).
- Background replacement: solid color or image file.
- Color spill suppression, shadow preservation, mask inversion.
- Batch queue with per-file status table.
- CLI (`argparse`) for headless operation.
- Auto-named output patterns (`{name}`, `{model}`, `{format}`, `{date}`).
- Export presets (JSON), recent files, settings persistence.
- Before/after split-view with draggable divider.
- System tray integration, toast notifications.
- Update checker (GitHub releases API).
- Model Manager dialog (view/delete cached ONNX files).
- PyQt6 dark theme, auto-installs all Python dependencies at startup.

## Roadmap archive — 2026-08-10 — ROADMAP.md

<details>
<summary>Original roadmap snapshot</summary>

```markdown
# AlphaCut Roadmap

This file tracks active and proposed work. Blocked items live in
`Roadmap_Blocked.md`. Completed delivery history lives in git history
and `CHANGELOG.md`.

## Active Items

No active roadmap items.

## Research-Driven Additions

### P0

### P1

### P2

### P3
```

</details>
