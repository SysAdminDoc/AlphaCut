# AlphaCut Roadmap

Remaining work only. Release history is in docs/RELEASES.md and the local CHANGELOG.md.

- Verify CUDA, DirectML and CoreML processing with representative media on the corresponding hardware.
- Exercise Docker and non-Windows source installation before presenting them as verified download options.
- Test long-video mask stability on real footage and document the measured limits.
- Configure a trusted Windows code-signing certificate.

## Research-Driven Additions

Added 2026-12-22 from RESEARCH.md. "Reproduced" means the fault was seen by running commit `98e1c43`.

### P0

- [ ] P0 — Keep the audio track in every export
  - Why: any video whose video stream comes first exports with no sound, and the audio checkbox is turned off for the user.
  - Evidence: reproduced. `get_video_info` returns before it reads later audio streams. `-shortest` cut a 40-second video to 10.1 seconds, and copying Opus or FLAC into MOV fails.
  - Touches: AlphaCut.py (`get_video_info`, `_encode`, `ChromaKeyWorker`, audio checkbox), tests/test_generated_media_cli.py
  - Acceptance: WHEN a video with sound is exported with audio on, the system SHALL write an audio stream for ProRes, WebM, MP4, HEVC, green screen, foreground/alpha and chroma key. WHEN the audio is shorter than the video, it SHALL keep every video frame. WHEN Opus or FLAC goes to ProRes, it SHALL convert the audio.
  - Complexity: M

- [ ] P0 — Save soft edges with their true color
  - Why: hair and soft edges come out darker than the source, which shows as a dark fringe on any light background.
  - Evidence: reproduced. (200,150,100) under a 50% mask is saved as (100,75,50) with alpha 128. EZ-CorridorKey #179 shows how visible a dark edge is.
  - Touches: AlphaCut.py (seven `Image.composite` calls, `composite_on_background`), new tests
  - Acceptance: WHEN a pixel has partial alpha, the system SHALL store the unmultiplied source color in PNG, ProRes, WebM and pipe output. WHEN the format has no alpha, it SHALL flatten so that none of the removed background shows.
  - Complexity: M

- [ ] P0 — Tag exports as BT.709 and convert with the matching matrix
  - Why: colors shift in every HD export.
  - Evidence: reproduced. 198,29,30 came back as 213,45,27 from ProRes. The ASWF encoding guide explains that an untagged encode is converted as BT.601.
  - Touches: AlphaCut.py (`_encode`, extraction, chroma-key filters), new tests
  - Acceptance: WHEN a BT.709 source is exported, the system SHALL tag primaries, transfer and matrix, and a flat swatch read back as BT.709 SHALL be within 3 levels per channel. WHEN a source is BT.601, its colors SHALL round-trip too.
  - Complexity: M

- [ ] P0 — Read FFmpeg's messages while it runs so damaged video can't hang a job
  - Why: the job stops for good with no error.
  - Evidence: reproduced. A clean clip finished in 18 seconds, and the damaged copy stopped at frame 28 of 600.
  - Touches: AlphaCut.py (extraction in `_process`, `_encode`, `ChromaKeyWorker`), new test
  - Acceptance: WHEN FFmpeg writes more messages than a pipe can hold, the system SHALL keep processing and SHALL keep the last lines for the error report.
  - Complexity: S

- [ ] P0 — Never delete finished frames or call a cut-short export a success
  - Why: a failed encode throws away hours of work, and a failed save gives a short video that looks finished.
  - Evidence: reproduced. Finished frames are removed after a failed encode, and one failed save gave 5 frames of 20 with a success message.
  - Touches: AlphaCut.py (`ProcessingWorker._process`, `_encode`), new tests
  - Acceptance: WHEN encoding fails, the system SHALL keep the finished frames so the next run goes straight to encoding. WHEN a frame can't be saved or the output is short, it SHALL report failure.
  - Complexity: M

- [ ] P0 — Resume only when the settings match, and keep previews away from saved progress
  - Why: a resumed job can mix old and new settings, and a 10-second preview erases an interrupted job.
  - Evidence: reproduced both.
  - Touches: AlphaCut.py (`_stable_resume_id`, resume check, `QuickPreviewWorker`), new tests
  - Acceptance: WHEN any setting that changes pixels differs, the system SHALL start over and say so. WHEN a preview runs, saved progress for the full job SHALL be unchanged.
  - Complexity: S

- [ ] P0 — Fix chroma key: green left in MP4, and a crash on cancel
  - Why: MP4 output isn't keyed at all, and cancelling closes the app.
  - Evidence: reproduced. The corner pixel stayed 0,254,0, and `_done(None)` reached the crash handler, which ends the process.
  - Touches: AlphaCut.py (`ChromaKeyWorker`, `_done`), new tests
  - Acceptance: WHEN a green-screen clip is keyed to a format without alpha, the system SHALL put the chosen background, or black, where the green was. WHEN the job is cancelled or fails, the app SHALL stay open and say what happened. `--no-audio` SHALL be honored.
  - Complexity: M

- [ ] P0 — Move to Pillow 13
  - Why: AlphaCut opens images people receive from others, and 12.3.0 has a critical JPEG flaw.
  - Evidence: GHSA-8g5g-8vmr-9782 (critical), GHSA-78g4-xqwv-q3g8 and GHSA-c6hw-5grf-ff96 (high), all fixed in 13.0.0.
  - Touches: requirements*.txt, requirements-build.lock, distribution notices, `Image.fromarray` calls
  - Acceptance: WHEN the dependency audit runs on each profile, it SHALL report no critical or high entry, and the test suite SHALL pass on Pillow 13.
  - Complexity: S

### P1

- [ ] P1 — Make the CUDA profile use the GPU (extends "Verify CUDA, DirectML and CoreML")
  - Why: people who follow the guide get CPU speed with no warning.
  - Evidence: reproduced. The profile installs onnxruntime-gpu 1.32.0 for CUDA 13 while the code looks for CUDA 12 names. With the matching libraries and `preload_dlls()`, CUDA ran. rembg #632 and #668 are the same complaint.
  - Touches: requirements-cuda.txt, requirements-cli-cuda.txt, AlphaCut.py (`_cuda_runtime_available`, `_runtime_diagnostics`), docs/GUIDE.md, tests
  - Acceptance: WHEN the CUDA profile is installed fresh on a supported NVIDIA PC, `--runtime-info` and a real job SHALL both report CUDA. WHEN a requested provider can't start, the system SHALL name the reason. JSON and pipe output SHALL stay clean.
  - Complexity: M

- [ ] P1 — Export odd-sized video
  - Why: MP4 and HEVC fail at the very end, after every frame is done.
  - Evidence: reproduced at 321x181.
  - Touches: AlphaCut.py (`_encode`), new test
  - Acceptance: WHEN width or height is odd and the format needs even sizes, the system SHALL pad by one pixel and finish.
  - Complexity: S

- [ ] P1 — Respect rotation in phone photos and video
  - Why: portrait photos export sideways, and resizing uses the wrong side.
  - Evidence: reproduced both.
  - Touches: AlphaCut.py (image open paths, `get_video_info`), new tests
  - Acceptance: WHEN a file carries a rotation, previews, sizes, `--max-res` and exports SHALL all use the upright picture.
  - Complexity: S

- [ ] P1 — Offer hardware encoders only when they work, and add AV1 on NVIDIA
  - Why: an encoder that FFmpeg lists can still fail on this PC, and today that costs the finished frames.
  - Evidence: reproduced. QSV was offered on a PC where it can't start. av1_nvenc worked there and isn't offered.
  - Touches: AlphaCut.py (encoder detection, format list), docs/GUIDE.md, tests
  - Acceptance: WHEN an encoder fails a one-frame trial, the system SHALL not offer it. WHEN it fails during a job, the system SHALL finish with the software encoder and say so.
  - Complexity: S

- [ ] P1 — Give a true disk-space figure before a job starts
  - Why: a long job fills the drive partway through.
  - Evidence: reproduced. It asks for 7 GB where about 240 GB is needed (computed). The streaming item in P2 removes most of the need.
  - Touches: AlphaCut.py (both disk checks), new test
  - Acceptance: WHEN free space is below the frames plus output estimate, the system SHALL stop before extraction and show both numbers.
  - Complexity: S

- [ ] P1 — Give batch outputs unique names
  - Why: two inputs with the same name overwrite each other.
  - Evidence: reproduced with clip.mp4 and clip.mov.
  - Touches: AlphaCut.py (`generate_output_name` and its batch callers), new test
  - Acceptance: WHEN two jobs in one batch would write the same path, the system SHALL number the later one, in the window and on the command line.
  - Complexity: S

- [ ] P1 — Make failures visible and leave a log behind
  - Why: the packaged app loses its crash log, unattended runs can wait on a message box, and Start does nothing without FFmpeg.
  - Evidence: read in the code, not reproduced (`_exception_handler`, `_start`).
  - Touches: AlphaCut.py, docs/GUIDE.md, new tests
  - Acceptance: WHEN the app crashes, the log SHALL be in `~/.alphacut`. WHEN it runs from the command line, watch folder or pipe, it SHALL exit with an error code and no dialog. WHEN FFmpeg is missing, Start SHALL say so.
  - Complexity: S

- [ ] P1 — Build the Docker images on Python 3.12 or newer (extends "Exercise Docker and non-Windows source installation")
  - Why: the pinned NumPy can't install on the Python the images use.
  - Evidence: NumPy 2.5.3 metadata requires Python 3.12 or newer. The images use 3.11 and 3.10. The build itself wasn't run.
  - Touches: Dockerfile, Dockerfile.gpu, docs/GUIDE.md, tests
  - Acceptance: WHEN each image is built from a clean checkout, it SHALL process a sample photo and video. The GPU image SHALL report CUDA on an NVIDIA host.
  - Complexity: S

- [ ] P1 — Add an update-check switch and a code signing policy (extends "Configure a trusted Windows code-signing certificate")
  - Why: the free signing program asks for both, and people should be able to turn off the only automatic network call.
  - Evidence: SignPath terms. `_check_updates_silent` runs at every start with no setting.
  - Touches: AlphaCut.py, installer script, README.md, docs/GUIDE.md, one hand-started release workflow
  - Acceptance: WHEN the switch is off, the app SHALL make no network request at startup. The README SHALL carry the policy, roles and privacy statement that SignPath lists.
  - Complexity: M

- [ ] P1 — Ship GPU support in the Windows download through DirectML (extends "Verify CUDA, DirectML and CoreML")
  - Why: the download most people use runs on the CPU only.
  - Evidence: DirectML 1.24.4 ran on the test PC, works across GPU makers and keeps the CPU provider. It is in maintenance and stops at opset 20. The WebGPU plugin isn't ready (see P3).
  - Touches: requirements-build.lock, AlphaCut-windows.spec, packaging, notices, AlphaCut.py (status line), docs
  - Acceptance: WHEN the packaged app runs on a PC with a DirectX 12 GPU, it SHALL use it and show the provider in use. WHEN the GPU fails or runs out of memory, it SHALL continue on the CPU and say so.
  - Complexity: M

### P2

- [ ] P2 — Leave empty frames empty
  - Why: when the subject walks out, faint ghosts appear.
  - Evidence: reproduced. A peak of 0.006 is stretched to 1.0 by the per-frame scaling.
  - Touches: AlphaCut.py (`predict_mask`), models.json, new test
  - Acceptance: WHEN a model's strongest response is below a per-model floor, the system SHALL write an empty mask. Frames with a clear subject SHALL be unchanged.
  - Complexity: S

- [ ] P2 — Make half precision work or remove the switch
  - Why: it does nothing today.
  - Evidence: reproduced. The model rejects float16 input and every frame falls back.
  - Touches: AlphaCut.py, models.json, docs/GUIDE.md
  - Acceptance: WHEN half precision is on, the system SHALL load a real fp16 file and run it, or the option SHALL not exist.
  - Complexity: S

- [ ] P2 — Apply invert and shadow in the same order everywhere
  - Why: the same settings can give different results in the window and on the command line.
  - Evidence: read in the code. `_cli_process_image` inverts before shadow and the window does the reverse.
  - Touches: AlphaCut.py (one shared function), new test
  - Acceptance: WHEN one photo and one set of settings go through the window worker, command line and pipe, the pixels SHALL match.
  - Complexity: S

- [ ] P2 — Convert or flag HDR video
  - Why: HDR phone footage exports with wrong colors and no warning.
  - Evidence: reproduced. BT.2020 and PQ tags are dropped.
  - Touches: AlphaCut.py (`get_video_info`, extraction), docs/GUIDE.md, new test
  - Acceptance: WHEN the source is PQ or HLG, the system SHALL convert it to BT.709 and say so in the log.
  - Complexity: M

- [ ] P2 — Warn about an FFmpeg with known flaws
  - Why: the user's own FFmpeg decodes untrusted video.
  - Evidence: ffmpeg.org/security.html lists 2026 fixes in 8.0.3, 8.1.2 and 9.0.
  - Touches: AlphaCut.py (startup check, `--runtime-info`), docs/GUIDE.md
  - Acceptance: WHEN the found FFmpeg release is older than the fixed one in its branch, the app SHALL show one dismissible notice. Unrecognized development builds SHALL not trigger it.
  - Complexity: S

- [ ] P2 — List unstable frames and publish measured limits (extends "Test long-video mask stability on real footage")
  - Why: the jitter-risk label is a guess from one frame.
  - Evidence: VideoMaMa++ appendix F describes a check that needs no reference matte. Using it for a frame list is untested. Tears of Steel is CC BY real footage.
  - Touches: AlphaCut.py (`inspect_mask_quality`, processing loop, preview), docs/GUIDE.md, new tests
  - Acceptance: WHEN a job finishes, the system SHALL list frames where the mask jumps, and selecting one SHALL open it. The guide SHALL state results for named clips, models and settings.
  - Complexity: M

- [ ] P2 — Clean background color out of soft edges
  - Why: Adobe users ask for exactly this, and rembg added it.
  - Evidence: Adobe Community 1621195 ("decontaminate edge colors"). rembg says its version is cheap enough for a whole batch. Do this after the straight-alpha fix.
  - Touches: AlphaCut.py (compositing), docs/GUIDE.md, new test
  - Acceptance: WHEN a soft edge over a known background is cleaned, its color SHALL be closer to the true foreground than without it, with alpha unchanged.
  - Complexity: M

- [ ] P2 — Process folders recursively and skip finished files
  - Why: big jobs come as folder trees and get interrupted.
  - Evidence: Upscayl #283 (20 reactions). LocalBG does both. AlphaCut has no recursive walk.
  - Touches: AlphaCut.py (`run_cli`, batch panel, `run_watch_folder`), docs/GUIDE.md, new tests
  - Acceptance: WHEN a folder is given, the system SHALL keep its structure in the output, and a second run with the same settings SHALL skip finished files.
  - Complexity: M

- [ ] P2 — Add destination presets with an alpha check
  - Why: people pick a format their editor shows as black.
  - Evidence: Adobe Community 39476. Resolve 21.1 lists no VP9, AV1 or H.265 alpha export on Windows. FFmpeg's own VP9 decoder ignores alpha.
  - Touches: AlphaCut.py (format picker, export end), docs/GUIDE.md, new tests
  - Acceptance: WHEN a destination is chosen (Premiere, After Effects, Resolve, Final Cut, CapCut, OBS or web), the system SHALL select a suitable format. WHEN an alpha export finishes, it SHALL decode a frame and confirm the transparency survived.
  - Complexity: M

- [ ] P2 — Accept image sequences as input
  - Why: renders and VFX shots arrive as numbered frames.
  - Evidence: HandBrake #2346 (48 reactions). AlphaCut only writes sequences.
  - Touches: AlphaCut.py (open dialog, probing, extraction, CLI), docs/GUIDE.md, new tests
  - Acceptance: WHEN a numbered sequence and frame rate are given, the system SHALL process it as one video and name any missing frames before it starts.
  - Complexity: M

- [ ] P2 — Help people coming from Unscreen and remove.bg
  - Why: two well-known services closed this year.
  - Evidence: Canva's shutdown notices, 2026-06-29 and 2026-12-01.
  - Touches: README.md, docs/GUIDE.md
  - Acceptance: The README SHALL have a short section that maps those tools' common tasks to AlphaCut steps and states its limits. Every step SHALL have been run. Do this after the P0 items.
  - Complexity: S

- [ ] P2 — Add BEN2, BiRefNet dynamic and optional BEN3
  - Why: newer models may hold hair and fine edges better, and these files are within DirectML's opset limit. Replaces the blocked MODNet entry, which scores worst for flicker in a 2026 comparison.
  - Evidence: BEN2 (MIT, 223 MB, opset 15), BiRefNet dynamic (MIT, 972 MB, opset 17), BEN3 (MIT plus DINOv3 License, 432 MB, opset 17). Quality on AlphaCut's footage and DirectML support need testing.
  - Touches: models.json, AlphaCut.py (`predict_mask`), docs/GUIDE.md, notices, tests
  - Acceptance: WHEN each model is chosen, it SHALL download, match its hash and run on CPU and DirectML. BEN3 SHALL show its license before download and keep the same candidate mask between frames.
  - Complexity: M

- [ ] P2 — Stream frames instead of extracting the whole video (resolves the blocked "Streaming frame pipeline")
  - Why: it removes the disk problem at its source.
  - Evidence: about 240 GB of temporary frames for ten minutes of 1080p30 (computed). Saving masks instead of finished frames keeps resume.
  - Touches: AlphaCut.py (`ProcessingWorker`), tests
  - Acceptance: WHEN a long video is processed, temporary disk use SHALL stay under 10% of today's. Resume, cancel, progress and output frames SHALL match the current behavior.
  - Complexity: L

- [ ] P2 — Click an object and carry corrections through the shot (resolves the blocked brush-propagation and optical-flow entries)
  - Why: fixing masks frame by frame is the slowest part of the job.
  - Evidence: EdgeTAM video as four ONNX files, 65 MB, Apache-2.0, opset 17. Sammie-Roto-2, MatteDesk and Kdenlive 25.04 work this way. Speed on CPU and DirectML needs live validation, so time a prototype first.
  - Touches: AlphaCut.py (new tracker engine, preview, processing loop), models.json, docs, tests
  - Acceptance: WHEN a user clicks an object or corrects one frame, the system SHALL follow it forward and backward, and a later correction SHALL update the frames around it.
  - Complexity: XL

### P3

- [ ] P3 — Store settings by name and write them safely
  - Why: adding a model or format can change someone's saved choice.
  - Evidence: read in the code. `_save_settings` stores list positions and writes the file in place.
  - Touches: AlphaCut.py (`load_settings`, `save_settings`, presets), new tests
  - Acceptance: WHEN the model list changes, saved choices SHALL stay the same. WHEN an old settings file is read, it SHALL be converted. An interrupted write SHALL leave the previous file intact.
  - Complexity: S

- [ ] P3 — Add a Copy diagnostics button
  - Why: the tracker is empty, so the first reports should arrive with useful facts.
  - Evidence: GPU reports in similar projects turn on provider and library versions (rembg #632, #668).
  - Touches: AlphaCut.py (About or log panel), docs/GUIDE.md
  - Acceptance: WHEN pressed, it SHALL copy the app, runtime, provider, FFmpeg and encoder details, with no file names or user folders.
  - Complexity: S

- [ ] P3 — Close the translation and screen-reader gaps
  - Why: some strings can't be translated, and the preview is silent to a screen reader.
  - Evidence: literal strings outside `_tr`. `SplitPreviewWidget` paints itself. Qt's guide covers accessible custom widgets, and WCAG 2.2 covers names and roles.
  - Touches: AlphaCut.py, locale_template.json, tests/gui_probe.py
  - Acceptance: WHEN a test locale is loaded, every visible string SHALL change. The preview SHALL expose a name, role and divider position, and the arrow keys SHALL move the divider.
  - Complexity: M

- [ ] P3 — Offer the blurred original or a video as the background
  - Why: it's a common wish in similar tools.
  - Evidence: obs-backgroundremoval #121 (6 reactions). LocalBG has the blur.
  - Touches: AlphaCut.py (`composite_on_background`, background picker, CLI), docs/GUIDE.md
  - Acceptance: WHEN blur or a video is chosen, preview and export SHALL match, and a short background video SHALL loop.
  - Complexity: M

- [ ] P3 — Open HEIC photos
  - Why: iPhones save HEIC by default.
  - Evidence: `IMAGE_EXTENSIONS` has no .heic. pillow-heif 1.9.0 supports Pillow 13. Check the licenses of its bundled libraries first.
  - Touches: requirements, AlphaCut.py, notices, packaging, new test
  - Acceptance: WHEN a HEIC photo is opened, it SHALL export upright with correct colors in source and packaged builds.
  - Complexity: S

- [ ] P3 — Write EXR sequences through FFmpeg (resolves the blocked EXR entry)
  - Why: it's cheap now, and VFX tools expect it.
  - Evidence: FFmpeg 9.0.1 writes RGBA EXR, so no new library is needed. Masks are 8-bit, so it adds compatibility, not precision. No user has asked.
  - Touches: AlphaCut.py (formats, `_encode`), docs/GUIDE.md, new test
  - Acceptance: WHEN EXR is chosen, the system SHALL write a linear RGBA sequence whose alpha matches the PNG sequence.
  - Complexity: S

- [ ] P3 — Retest the WebGPU runtime as the follow-up to DirectML (replaces the blocked NCNN and Vulkan entry)
  - Why: Microsoft is steering new work away from DirectML.
  - Evidence: Microsoft's WebGPU page. The 0.6.0 plugin failed to start on the test PC, on both its Direct3D 12 and Vulkan paths.
  - Touches: requirements, AlphaCut.py (providers)
  - Acceptance: WHEN a newer plugin runs every listed model with the same masks as the CPU, the system SHALL offer it as a profile.
  - Complexity: M
