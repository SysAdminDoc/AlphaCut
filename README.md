# AlphaCut v1.6.14

![Version](https://img.shields.io/badge/version-1.6.14-7560ef?style=flat-square) [![Source license](https://img.shields.io/badge/source_license-MIT-2ea44f?style=flat-square)](LICENSE) ![Platform](https://img.shields.io/badge/platform-Windows-0078d4?style=flat-square)

<p align="center">
  <a href="https://ko-fi.com/X8K126YVER">
    <img height="42" src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" alt="Buy me a coffee on Ko-fi" />
  </a>
</p>

<p align="center">
  <sub><em>If this project helps you, a coffee helps me keep working on it.</em></sub>
</p>

<img src="assets/brand/alphacut.png" alt="AlphaCut cut-plane logo" width="72" align="right">

Remove a background. Keep control of the mask.

AlphaCut is a desktop app for local image and video cutouts. Compare the original with the result, paint corrections into the mask and export for the editor you already use. There's also a command line for batch work and watched folders.

[**Download for Windows**](https://github.com/SysAdminDoc/AlphaCut/releases/download/v1.6.14/AlphaCut-Setup-1.6.14.exe) · [Portable download](https://github.com/SysAdminDoc/AlphaCut/releases/download/v1.6.14/AlphaCut-windows.exe) · [User guide](docs/GUIDE.md)

Windows downloads use CPU inference. Python isn't required. Install FFmpeg separately for video; image cutouts work without it. The downloads are unsigned, so Windows may show an unknown-publisher warning. Compare your download with the [release checksums](https://github.com/SysAdminDoc/AlphaCut/releases/download/v1.6.14/SHA256SUMS.txt).

![AlphaCut comparing a backpack photograph with its transparent cutout](docs/images/01-comparison.png)

Actual AlphaCut window with a generated sample photograph. U2Net produced the cutout on CPU; the result wasn't retouched.

## What you can do

- Check the cutout before exporting. Drag the before/after divider or switch to a grayscale mask to spot holes and rough edges.
- Use a region selection and keep/remove brushes when the first mask needs work. Edge softness and spill controls are available for further adjustment.
- Export transparent PNGs or alpha video. Solid-color and image backgrounds let you prepare an opaque export too.
- Process a queue of images and videos, save presets or watch a folder from the command line.

![AlphaCut showing the grayscale mask and its coverage summary](docs/images/02-mask.png)

The mask summary describes this preview frame. Its jitter-risk indicator is a heuristic, not a quality score for the whole video.

## Make your first cutout

1. Open a photo with **Browse**.
2. Choose **u2net** for a general subject, or **u2net_human_seg** for a person.
3. Click **Preview** and inspect the mask. The processing buttons stay below the scrollable settings.
4. Use **Start Processing** and choose where to save the PNG.

The first use downloads the selected model. Download sizes vary, and larger models can take time to load. Once cached, that model can process media without a network connection.

## Choose an export

| Your next step | Output to try |
| --- | --- |
| Use a cutout in a slide, shop listing or image editor | Transparent PNG |
| Composite video in an editor that supports alpha | ProRes 4444 or WebM VP9 with alpha |
| Deliver ordinary video with a replacement background | H.264, HEVC or AV1 |
| Work with separate foreground and mask assets | PNG sequence, grayscale matte or foreground/alpha pair |

Alpha support varies between players and editors. Test a short clip in your destination app. Animated GIF and WebP are available for short clips, with a memory check before export.

## Run from source

Use Python 3.12 or newer. Windows, Linux and macOS source profiles are available; this release was exercised on Windows with CPU inference.

```powershell
git clone https://github.com/SysAdminDoc/AlphaCut.git
cd AlphaCut
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python AlphaCut.py
```

On Linux/macOS, use `.venv/bin/python`. See the [guide](docs/GUIDE.md#accelerator-profiles) for CUDA, DirectML, CoreML and headless environments. Startup checks dependencies but never installs or removes packages.

A command-line image cutout:

```powershell
.venv\Scripts\python AlphaCut.py -i photo.jpg -m u2net -o cutout.png
```

The [complete CLI reference](docs/GUIDE.md#cli-reference) covers batch jobs, watch folders and video exports. Exact model names take priority; ambiguous names are rejected.

## Privacy and practical limits

Your images and video are processed locally. AlphaCut checks GitHub for updates at startup, and you can turn that off under **Help > Check for Updates at Startup**. It downloads a model the first time you use it. Settings, recent paths, logs and cached models are stored in `~/.alphacut`.

Results depend on the subject, lighting and model. Fine hair, motion blur and low-contrast edges can need manual corrections. The video pipeline uses per-frame segmentation, not a dedicated temporal matting model. There's no blanket speed or quality guarantee.

## Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io), certificate by [SignPath Foundation](https://signpath.org). AlphaCut hasn't been accepted into that program yet, so its Windows downloads are unsigned for now.

- Committers and reviewers: [SysAdminDoc](https://github.com/SysAdminDoc)
- Approvers: [SysAdminDoc](https://github.com/SysAdminDoc)

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it. There are two such requests. The update check asks GitHub for the latest release number when the app starts, and you can turn it off in the installer or under **Help**. A model you pick for the first time is downloaded from GitHub. Neither request includes your files, settings or anything that identifies you beyond the connection itself.

## Development

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.\packaging\windows\build-release.ps1
```

The local build creates the Windows executable and installer, `AlphaCut-windows.exe.sha256`, `AlphaCut-Setup-<version>.exe.sha256` and `dist/SHA256SUMS.txt`. Without a configured signing certificate these are produced unsigned.

[User guide](docs/GUIDE.md) · [Release notes](docs/RELEASES.md) · [Original artwork and review archive](https://github.com/SysAdminDoc/AlphaCut/tree/main/assets/concepts/2026-09-08-marketing) · [Report a problem](https://github.com/SysAdminDoc/AlphaCut/issues)

## License

AlphaCut's source is [MIT licensed](LICENSE). Windows downloads also contain PyQt6 (GPLv3) and other dependencies with their own terms. The combined Windows distribution is provided under GPLv3-compatible terms, with [notices and source-rebuild information](docs/distribution/NOTICE.txt). Model files are separate downloads governed by their respective licenses.
