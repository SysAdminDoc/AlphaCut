# AlphaCut guide

[Back to the README](../README.md)

## Working with images and video

Open a file with **Browse**, or add several with **Browse Batch**. Pick the model for your subject, then use **Preview** to inspect the result before exporting. The left settings panel scrolls independently of the preview.

**Compare** shows a draggable original/result divider. Use **Mask Gray** to inspect soft edges, **Mask B/W** for coverage, or **Mask Overlay** to find holes. The mask summary describes the current preview frame. Its jitter-risk label is a heuristic, not a measurement across an entire video.

The mask toolbar includes a region selector and paint brushes for keeping or removing parts of the subject. Undo reverses the last stroke. Clear removes all manual mask edits. Changes apply to previews and exports.

Images export as PNG. Transparent PNG, ProRes 4444 and WebM VP9 are useful when the next editor supports alpha. H.264 and HEVC don't preserve transparency in this workflow; choose a solid/image background, green screen or a separate foreground/alpha pair instead. Check a short clip in the editor where you'll use it.

### Pick a format by program

If you know where the video is going, choose the program under **For use in** (or `--for`) and AlphaCut picks the format.

| Program | Format | `--for` |
|---|---|---|
| Premiere Pro, After Effects | ProRes 4444 | `premiere`, `after-effects` |
| DaVinci Resolve, Final Cut Pro | ProRes 4444 | `resolve`, `final-cut` |
| CapCut | Green screen | `capcut` |
| OBS Studio | WebM VP9 | `obs` |
| Web page | WebM VP9 | `web` |

Reports about transparent video in CapCut disagree, so you get a green screen for its chroma key tool. Transparent WebM plays in Chrome, Edge and Firefox. Safari plays the file but shows a solid background.

After a transparent export (ProRes, WebM, animated WebP or GIF), AlphaCut reads a frame back from the finished file and looks for its clear parts. The log says what it found. If the transparency got lost, the job ends with an error and keeps both the file and the finished masks, so another format doesn't have to start over.

For video, Preview samples the scrub position. **10s Preview** renders a short segment. Benchmark estimates duration from sample frames; it isn't a guaranteed finish time. Frame skipping reuses masks and can lose moving edges. Temporal smoothing can help consistency, but it doesn't turn a per-frame model into a temporal matting model.

Batch jobs run sequentially and allow per-job model/format overrides. Presets save settings; the recent-files list keeps up to 20 paths. Output naming supports `{name}`, `{model}`, `{format}` and `{date}`.

## Install from source

Use Python 3.12 or newer in a virtual environment. The Windows release was built with Python 3.13.

```powershell
git clone https://github.com/SysAdminDoc/AlphaCut.git
cd AlphaCut
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python AlphaCut.py
```

On Linux/macOS, use `.venv/bin/python` in those commands. FFmpeg and ffprobe must be on PATH for video. Download them from the [FFmpeg project](https://ffmpeg.org/download.html) or your operating system's package manager. They're not bundled with the Windows downloads.

### Accelerator profiles

Use a separate virtual environment for each runtime profile. Don't install CPU, CUDA and DirectML wheels over one another.

| Runtime | Desktop profile | Headless profile |
| --- | --- | --- |
| CPU | `requirements.txt` | `requirements-cli.txt` |
| NVIDIA CUDA | `requirements-cuda.txt` | `requirements-cli-cuda.txt` |
| Windows DirectML | `requirements-directml.txt` | `requirements-cli-directml.txt` |
| macOS CoreML | `requirements-coreml.txt` | `requirements-cli-coreml.txt` |

Install the chosen file with `.venv\Scripts\python -m pip install -r <file>`, then run `.venv\Scripts\python AlphaCut.py --runtime-info`. Use `.venv/bin/python` on Linux/macOS. The CUDA profile brings the NVIDIA libraries it needs, about 2 GB, so all you install yourself is a current NVIDIA driver. The job log and the status line name what's in use. If the graphics card can't start or runs out of memory, AlphaCut says why and carries on with the processor. On a Mac, the pinned ONNX Runtime needs macOS 14 or newer and Apple silicon.

## CLI examples

Exact model names avoid ambiguous choices such as `BiRefNet`.

```powershell
# A transparent image
.venv\Scripts\python AlphaCut.py -i photo.jpg -m u2net -o cutout.png

# Alpha video for an editor that accepts ProRes 4444
.venv\Scripts\python AlphaCut.py -i video.mp4 -f prores -m birefnet-general

# Replace the background
.venv\Scripts\python AlphaCut.py -i video.mp4 -f mp4 --bg-image beach.jpg

# Take the old background's color out of hair and soft edges
.venv\Scripts\python AlphaCut.py -i portrait.mp4 -f prores --clean-edges

# Reduce green spill and retain estimated ground shadows
.venv\Scripts\python AlphaCut.py -i greenscreen.mp4 -f prores --spill 60 --shadow 40

# Multiple inputs, preserving each output
.venv\Scripts\python AlphaCut.py -i one.mp4 two.mp4 -f webm --frame-skip 3

# A folder with everything below it. Run it again to carry on or to pick up new files
.venv\Scripts\python AlphaCut.py -i C:\Shoot -o C:\Shoot-cut -f prores

# Numbered frames as one video
.venv\Scripts\python AlphaCut.py -i C:\Render\shot_0001.exr --fps 24 -f prores

# Separate foreground and alpha for an editor without alpha-video support
.venv\Scripts\python AlphaCut.py -i video.mp4 -f fg_alpha -m u2net

# Remove the subject instead
.venv\Scripts\python AlphaCut.py -i video.mp4 -f prores --invert --bg-color 0,0,0

# Process stable files in a local folder once
.venv\Scripts\python AlphaCut.py --watch-folder C:\AlphaCut\inbox --watch-output C:\AlphaCut\out --watch-preset C:\AlphaCut\preset.json --watch-once --json
```

### Folders

Give `-i` a folder, drop one on the window or use **File > Open Folder**. AlphaCut goes through every video and image in it, subfolders included, and builds the same folder structure in the output. The default output is a new folder next to the original with `_alphacut` added to its name. It keeps a list of finished files there (`.alphacut-finished.json`). Run the same thing again and it skips everything that's done, redoes the file it was interrupted on and picks up new or changed ones. Exports made with other settings stay as they are unless you add `-y`.

### Image sequences

Numbered frames such as `shot_0001.png` can be opened as one video. In the window, use **File > Open Image Sequence**, pick any frame and enter the frame rate. On the command line, add `--fps`. PNG, JPEG, TIFF, BMP, WebP, TGA and EXR work. EXR frames are converted from linear light to ordinary sRGB. If frames are missing, AlphaCut lists them and doesn't start.

### Watched folders

Watch mode processes stable media files in the folder itself, or in its subfolders too with `--recursive`, and saves signatures in the output folder. A long-running watch retries failed jobs after the retry interval. Keep output separate from input to avoid reprocessing exported files.

### Pipes and JSON

Raw pipe output is RGBA frames, not a self-describing video file. Read the dimensions and frame rate from the stderr `PIPE_HEADER`; pass those exact values to the downstream FFmpeg command. Use a binary-safe shell. Don't copy a fixed 1920x1080 example for a different source size.

JSON mode writes line-delimited events. Successful inputs emit `done`; a successful run ends with `complete`. Files that a folder run skips emit `skipped`. Failures return a nonzero exit code and end with `failed`. Unknown or ambiguous model names fail before processing.

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `-i`, `--input` | None | Videos, images or folders |
| `--fps` | None | Open numbered images as one video at this frame rate |
| `-o`, `--output` | Auto-named | Output file, or output folder when the input is a folder |
| `-m`, `--model` | `u2net_human_seg` | Exact model name, or a unique partial match |
| `-f`, `--format` | `mp4` | mp4, hevc, av1, prores, webm, webp_anim, gif_anim, png_seq, greenscreen, matte, fg_alpha, mp4_nvenc, hevc_nvenc, av1_nvenc, mp4_qsv, hevc_qsv |
| `--for` | None | Pick the format for a program instead: premiere, after-effects, resolve, final-cut, capcut, obs, web |
| `--gpu-device` | -1 (auto) | GPU device index for inference |
| `--allow-large-animation` | None | Override animated WebP/GIF RAM safety refusal |
| `--max-res` | 0 (original) | Max resolution |
| `--edge` | 0 | Edge softness (0-100) |
| `--shift` | 0 | Mask shift (-20 to +20) |
| `--temporal` | 0 | Temporal smooth (0-7) |
| `--frame-skip` | 1 | Process every Nth frame |
| `--invert` | None | Invert mask |
| `--clean-edges` | None | Take the old background's color out of hair and other soft edges |
| `--spill` | 0 | Spill suppression (0-100) |
| `--spill-color` | green | Spill color: green, blue, red |
| `--shadow` | 0 | Shadow preservation (0-100) |
| `--bg-color` | None | Background R,G,B |
| `--bg-image` | None | Background image path |
| `--no-audio` | None | Strip audio |
| `-y`, `--overwrite` | None | Overwrite output without confirmation |
| `--chroma-key` | None | Key by color instead of AI when a green or blue screen is found. Works with every format and background |
| `--pipe` | None | Stream raw RGBA to stdout for FFmpeg pipelines |
| `--json` | None | Emit newline-delimited JSON progress/status/error events; failures exit non-zero and end with a `failed` event |
| `--watch-folder` | None | Poll a local folder and process stable media files as they arrive |
| `--watch-output` | `<watch-folder>/alphacut_out` | Output directory for watch-folder jobs |
| `--watch-preset` | None | Preset JSON path or saved GUI preset name for watch-folder jobs |
| `--watch-output-pattern` | `{name}_alphacut` | Output naming pattern for watch-folder jobs |
| `--recursive` | None | Include subfolders of the watched folder and keep their structure |
| `--watch-interval` | 2.0 | Seconds between watch-folder scans |
| `--watch-stable-seconds` | 2.0 | Seconds a file size/mtime must remain unchanged before processing |
| `--watch-retry-seconds` | 30.0 | Seconds before retrying a failed watch-folder job |
| `--watch-state` | `<watch-output>/.alphacut-watch-state.json` | Processed-file signature state file |
| `--watch-once` | None | Process currently stable watch-folder files, then exit |
| `--runtime-info` | None | Print ONNX Runtime provider diagnostics and install profile guidance |

## Models

The [registry](../models.json) lists 12 entries, including model URLs, preprocessing settings, expected SHA-256 and declared licenses. Models are downloaded separately on first use and verified against those hashes. A hash mismatch refuses the file.

Start with `u2net_human_seg` for people, `u2net` for general subjects or `u2netp` for a smaller initial download. ISNet and the BiRefNet variants offer other subject/task choices. Compare them on your own footage. Speed, hair detail and edge quality depend on the model, scene, resolution and hardware.

U2Net references: [upstream project](https://github.com/xuebinqin/U-2-Net) and the [rembg model distribution](https://github.com/danielgatis/rembg). Review each model's own terms before redistribution; the application's source license does not replace them.

## Limits and troubleshooting

- **Soft or missing edges:** inspect the mask, try another model and use the paint tools. Fine hair, motion blur and low-contrast backgrounds can need manual work.
- **Frames where the subject has left:** the U2Net, Silueta and ISNet general models give an empty mask when they find almost nothing, so no faint ghosts are left. The anime model answers just as weakly when somebody is there, so it still stretches whatever it finds.
- **The old background shows in hair and soft edges:** turn on **Clean edge colors** (`--clean-edges`). It works out what color each soft pixel would have without the background behind it. The mask and the solid parts of the picture don't change. On test pictures with known colors it took away about a quarter of the error, so it helps but won't rescue a poor mask. It adds roughly a quarter of a second per 1080p frame.
- Video exports require FFmpeg. Graphics card encoders (NVIDIA H.264, H.265 and AV1, Intel H.264 and H.265) appear only after a one-frame trial works on your PC. If one fails during a job, AlphaCut finishes with the matching software encoder and says so in the log.
- **FFmpeg notice:** AlphaCut checks your FFmpeg's version against the fixes on [FFmpeg's security page](https://ffmpeg.org/security.html). An older release gets one notice you can dismiss, and `--runtime-info` lists it too. Development builds and packages from a Linux distribution aren't judged, because their version number doesn't show what has been fixed.
- **HDR video:** PQ and HLG footage, which is what most phones record as HDR, is converted to standard color (BT.709) before anything else happens. The log says so. Very bright highlights come out a little darker than white. This needs an FFmpeg with the `zscale` filter. Without it you get a warning, and the colors will look washed out.
- The 1.6.14 Windows download runs the models on the processor. Later downloads use the graphics card through DirectML, whoever made it, as long as Windows 11 is up to date (its own DirectML has to be 1.15 or newer). On an older Windows the log says so and the processor does the work. CUDA needs a source install.
- Animated GIF/WebP export keeps frames in memory. The app rejects unsafe estimates by default. Prefer video or PNG sequences for long clips. `ALPHACUT_ANIMATION_MEMORY_LIMIT_MB` sets the budget; `--allow-large-animation` deliberately overrides the refusal and can exhaust RAM.
- **Interrupted jobs:** start the same video again to continue. AlphaCut keeps the finished masks in `~/.alphacut`, and it starts over if the source file, model or a mask setting changed. A new background, format or quality reuses the masks. If encoding fails, the next run goes straight back to encoding.
- Two jobs can work on the same video at once. The second one keeps its masks apart, and it can't be resumed.
- **Disk space:** the masks for one minute of 1080p film at 24 frames a second took about 370 MB. They're deleted when the export is done. If the drive can't hold the masks and the export, the job stops before it starts and tells you how much it needs and how much is free.
- **The app closed by itself:** the details are in `~/.alphacut/crash.log`. Commands, watched folders and `--pipe` never open a message box. They print the error and exit with a nonzero code.

Settings, presets, model downloads and logs live under `~/.alphacut`. Media processing is local. The only automatic network request is the update check at startup, which asks GitHub for the latest release. Turn it off with **Help > Check for Updates at Startup**. Models you haven't used yet are downloaded when you pick them. Startup never installs or uninstalls Python packages.

## Docker

These are source-build options, not prebuilt images validated in this Windows release. Install Docker and, for CUDA, the NVIDIA Container Toolkit first.

```bash
docker build -t alphacut .
docker run --rm -v /path/to/media:/data alphacut -i /data/video.mp4 -f webm -o /data/output.webm
docker run --rm -v /path/to/watch:/watch -v /path/to/output:/output alphacut --watch-folder /watch --watch-output /output --watch-once --json

docker build -f Dockerfile.gpu -t alphacut:gpu .
docker run --rm --gpus all -v /path/to/media:/data alphacut:gpu -i /data/video.mp4 -f webm --gpu-device 0
```

## Development and Windows builds

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.\packaging\windows\build-release.ps1
```

The maintained spec includes the model registry, locale template and app icon. The installer is per-user. Build and inspect the distributables locally before uploading a release.

Set `ALPHACUT_SIGN=1` to request signing using a suitable configured certificate. You can also set `ALPHACUT_SIGN_CERT_SHA1`, or a certificate path/password via `ALPHACUT_SIGN_CERT_PATH` and `ALPHACUT_SIGN_CERT_PASSWORD`. `ALPHACUT_SIGNTOOL` can locate the signing tool. A requested but unavailable signing configuration fails the build.

`.github/workflows/release-signed.yml` builds the same files on a GitHub runner so SignPath can sign them. It only starts by hand and publishes nothing. The [code signing policy](../README.md#code-signing-policy) says who approves a release.

The public Windows package combines AlphaCut's MIT source with PyQt6 and other components under their own terms. See [distribution notices](distribution/NOTICE.txt) and the corresponding-source downloads linked from the release. Source profiles for other platforms are not installation guarantees.
