# AlphaCut marketing review

This folder preserves the work behind AlphaCut v1.6.14. Direction 01 is the selected application identity. Earlier concepts and failed capture attempts remain for comparison; they aren't current product screenshots.

## Preserved originals

`originals/manifest.json` records 33 original files from v1.6.13 at commit `14fbb0687880c8fba99e5ce5c9453c7943b5b101`. This includes the earlier logo prompt pack and the exact decoded embedded icon. The original 16-pixel icon has a broken PNG data stream. Both Pillow and Qt fail to decode it; it is preserved as evidence, not a usable asset.

## Logo concepts

- `direction-01-cut-planes.png` and `direction-01-prompt.txt`: a violet and blue two-plane mark. The original RGBA output is retained without edits. Its transparent exterior and corner pixels were checked.
- `direction-02-cutout-aperture.png` and `direction-02-prompt.txt`: an alternate cutout-frame concept. It is retained for comparison, not selected.

Direction 01 has the clearer silhouette. Its two planes read as a separated layer without relying on a thin outline or a letterform. Direction 02 becomes fragmented at small sizes. The matched `icon-size-review-r2.png` compares both at 16, 24, 32, 48, 64, 128 and 256 pixels on dark and light surfaces. The earlier clipped review sheet is retained too.

The selected master has genuine zero-alpha exterior pixels, not a painted checkerboard. `packaging/prepare_brand.py` crops transparent padding and creates the production PNG and multi-size ICO without redrawing the mark. `icon-file-verification.json` records the source checks. The application and installer use the resulting icon.

## Sample processing

`sample-backpack-original.png` is a synthetic photograph of a fictional, unbranded backpack, with its exact generation brief in `sample-photo-prompt.txt`. It is the input image, not a fabricated processing result.

AlphaCut's actual CPU inference produced `processing-r1/backpack-u2netp.png` and `processing-r2/backpack-u2net.png`. Each directory records the model download's verified hash and the input/output hashes. The U2Net result resolves the carry-handle opening better than the lightweight model. Neither result has been retouched.

## Screen review

The captures render the real Qt window on the offscreen backend at 125% scale. Startup update checks and the system tray were disabled in the test harness; no personal media or settings were used. Later exports supply a deterministic save-picker return path, then run the real processing worker. The screenshots are not illustrated interface mockups.

- `source-r1`: rejected because the offscreen renderer had not loaded the system fonts. Missing glyphs are a capture-environment failure, not an approved product image.
- `source-r2`: the same v1.6.13 application with Windows fonts loaded. The baseline review showed an undersized preview and low-contrast secondary labels.
- `source-r3`: initial v1.6.14 layout and real export. A report-field typo interrupted the acceptance record; its images remain.
- `source-r4`: export passed, but the narrow-window review exposed an overlapping toolbar.
- `source-r5`: retained the failed narrow-window assertion and the captures made before it.
- `source-r6`: corrected the small-window layout. A transparent window background and inconsistent arrows still needed work.
- `source-r7`: approved source layout, opaque dark background and readable controls. All five states and the untouched export are retained.
- `packaged-r1` and `packaged-r2`: startup failures, with no approved screenshots. The second attempt isolated the import error to packaged DLL discovery. Summaries remain in their folders.
- `packaged-r3`: the rebuilt executable completed real U2Net preview and full-resolution PNG export. Its embedded registry, locale and icon passed the same acceptance checks.
- `installed-r1`: actual silent installation, real installed-executable preview/export and successful silent removal of the test installation. No existing installation was overwritten. This set supplies the selected README images.
- `installed-r2`: a second complete installation/review/removal cycle for the final installer, including the updated guide and selected screenshots.

Each completed processing review includes input, model, result and screenshot hashes. Frozen reviews also identify the exact executable. `selected-captures.json` maps the published images back to their installed-app originals. `readme-review-r1` and `readme-review-r2` contain desktop/mobile dark/light layout reviews using GitHub's Markdown rendering with a local stylesheet, not captures of the live repository page. The second review keeps the badges together and verifies the final source-install examples.

`video-r1` contains a one-second, six-frame fixture made from the same generated photograph. The exact packaged app decoded it through FFmpeg and exported six 240x160 RGBA PNG frames with real U2Net inference. This is a pipeline check, not evidence of temporal stability on real footage.

## Review limits

The sample photograph is generated; model inference and the exported alpha are real. No result was retouched. This pass validates CPU image processing and the documented Windows package. It doesn't establish long-video quality, accelerator performance or non-Windows compatibility. The Windows downloads are unsigned. Native save dialogs, the tray and startup update checks aren't part of the isolated screenshot harness.
