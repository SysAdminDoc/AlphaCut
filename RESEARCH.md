# AlphaCut engineering notes

## Current direction

AlphaCut v1.6.14 keeps the desktop and command-line workflow. Its role is background removal and mask correction, not a full video editor. The marketing pass is checked against the running app and local tests.

The earlier survey is preserved unchanged in the [original-file archive](assets/concepts/2026-09-08-marketing/originals/RESEARCH.md). Its v1.6.0 findings and line numbers are historical, not a current defect list.

## Observations from this pass

The v1.6.13 baseline had 95 passing tests. New tests reproduced an undecodable icon, omitted package data, startup package installation and ambiguous model selection. Small-window review found a preview/toolbar overlap. These paths now have regression coverage.

The updated UI expands the preview, keeps processing actions below scrolling settings and lets the right column scroll at smaller sizes. Image mode says PNG. Opaque window backgrounds and readable arrows improve captures on both README themes.

The cut-plane logo stays identifiable at actual icon sizes on light and dark surfaces. Both concepts and prompts are retained, along with rejected review images. The backpack photograph is a generated input fixture. Its cutout and GUI export are real U2Net processing results.

## Evidence boundaries

Release review uses Qt offscreen in a task-owned profile at 125% scale. It runs real CPU inference and the GUI export worker. The harness supplies the save-picker result; tray behavior and startup updates aren't part of that capture.

Video integration tests use generated fixtures and a fake full-foreground model. They verify FFmpeg output/error handling, not hair detail or video mask quality. GPU, Docker, non-Windows installation and long-video stability still need separate verification. The preview quality summary is a heuristic, not a measured temporal score.

## Distribution

Original application source remains MIT licensed. Windows downloads combine it with GPLv3 PyQt6 and separately licensed Qt/runtime components. Notices and matching source-download information accompany the build. Unused Qt PDF and software OpenGL components are excluded because the app has no corresponding view.

No trusted Windows signing certificate is configured. Checksums establish file identity, not publisher trust.

## References

- [U2Net model project](https://github.com/xuebinqin/U-2-Net)
- [rembg model distribution](https://github.com/danielgatis/rembg)
- [Qt open-source obligations](https://www.qt.io/development/open-source-lgpl-obligations)
- [PyQt licensing](https://www.riverbankcomputing.com/software/pyqt/intro)
- [Current model registry](models.json)
- [Distribution notices](docs/distribution/NOTICE.txt)
