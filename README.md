<img src="icon.png" width="128" alt="SOLBE icon">

# SOLBE

[日本語](README.ja.md)

Simulated Optics, Lens Bokeh & Emulsion

An iOS app that adds large-aperture lens bokeh to smartphone photos and computes the color and grain of shooting them on film and printing on paper.

The film engine is a Swift and Metal port of [spektrafilm](https://github.com/andreavolpato/spektrafilm) with custom grain and scanner models. Film simulation works with just the IPA. Bokeh needs four additional files.

## Additional files

Open a photo and import the archives from Files on the lens screen.

- `lenspacks_hc3.aar` (Releases): Hasselblad HC 50 II, 80, and 150 lens data
- `lama_w1.aar` (Releases): LaMa background inpainting model
- `depthpro2-s_w1.aar` (not distributed, non-commercial research only): Depth Pro 2 S for preview
- `depthpro2-h_t2_w8.aar` (not distributed, non-commercial research only): Depth Pro 2 H+ for export

See [ARCHIVES.md](ARCHIVES.md) to build the Depth Pro 2 archives on Colab without a Mac, and [Custom lenses in ARCHIVES.md](ARCHIVES.md#custom-lenses) to add custom lenses from optical prescriptions.

## Input

DNGs from [Adobe Project Indigo](https://research.adobe.com/articles/indigo/indigo.html) work best:

- Merged from multiple frames and saved as pre-demosaic Bayer RAW.
- Indigo stacks underexposed frames, so highlights clip less than in single-shot DNGs. Negative film highlights are hard to reproduce from a clipped input.

ProRAW, standard DNG, HEIC, JPEG, PNG, and TIFF also open.

## Pipeline

### RAW

RAW files are decoded into linear RGB with `CIRAWFilter`, with sharpening disabled so it does not interfere with film grain.

### Bokeh

Bokeh runs in linear light before the film stage, so grain lands on top of the blur. Depth Pro 2 estimates the depth map, the focus point and f-number set each pixel's circle of confusion (CoC), and PSFs are precomputed by ray tracing the target lenses' patent prescriptions across 7 wavelengths and 8 field heights.

1. Align the depth map to photo edges, compute per-pixel CoC, and subtract blur already from the input lens by the difference of squared radii.
2. Inpaint background hidden behind the foreground with LaMa, excluding the color-mixed band just outside foreground edges.
3. Separate foreground and background colors blended at edge pixels.
4. Split pixels into CoC layers, spread light by the PSF, and redraw highlight bokeh behind the focus plane.
5. Composite background back to front and foreground front to back, then lay foreground over background.
6. Add vignetting, glass tint, and veiling glare from internal reflections.

### Film

1. Upsample RGB to a spectrum with Hanatos 2025, Arctic 2026 (beta), or Mallett 2019 and weight by each layer's spectral sensitivity to get exposure.
2. Add in-emulsion scatter and multi-bounce halation off the film base.
3. Map exposure to dye density via characteristic curves, with intra-layer, inter-layer, and spatial DIR coupler inhibition.
4. Place dye clouds and integrate them per pixel to match datasheet granularity. Previews use a Gaussian approximation.

### Print and scan

For prints, enlarger light passes through the negative with its orange mask, running exposure and development again with the paper's spectral sensitivity and characteristic curves.

For direct scans, each scanner profile reads the film through its own spectral response. Negatives are inverted with per-stock, per-scanner RGB gammas to keep grays neutral across brightness levels, and color negatives on the SP-3000 and HS-1800 add linear and logarithmic color-mixing stages to match lab scans. Reversal stocks apply a fixed per-scanner color correction to bring transmitted light closer to how the slide looks by eye.

## Install

Requires an iPhone running iOS 26 or newer. Bokeh targets models with GPU Neural Accelerators and at least 12 GB of memory, such as iPhone 17 Pro and iPhone Air.

Download the IPA and distributable archives from [Releases](https://github.com/shibten/SOLBE/releases) and sideload the IPA with [AltStore](https://altstore.io/), [SideStore](https://sidestore.io/), [iloader](https://iloader.app/), or a similar tool using your Apple ID (free accounts work).

- With SideStore 0.7.0 and a free Apple ID, the Increased Memory Limit entitlement can be dropped, capping memory at ~3.3 GB and crashing exports. Install with iloader instead ([SideStore #1616](https://github.com/SideStore/SideStore/issues/1616)), or enable **Memory Safety Limit** on the export screen.
- In LiveContainer, enable "Fix File Picker" in SOLBE's app-specific settings. The memory limit follows how LiveContainer itself is signed.

## Build

Requires a Mac with Xcode 27+ (iOS 27 SDK), Metal Toolchain, and Python 3.10+.

1. Run `xcodebuild -downloadComponent MetalToolchain` if Metal Toolchain is not installed.
2. Set a unique `PRODUCT_BUNDLE_IDENTIFIER` in `ios/Scripts/generate_xcodeproj.py` and run `python3 ios/Scripts/generate_xcodeproj.py` to generate `ios/SOLBE.xcodeproj`.
3. In Xcode under Signing & Capabilities, select your development team and run on an iPhone with a provisioning profile that includes Increased Memory Limit.
4. Run `bash ios/Scripts/build_ipa.sh` to build an ad hoc signed arm64 Release IPA at `ios/build/SOLBE.ipa`.

Release IPAs are built from release tags by the [release workflow](.github/workflows/release.yml).

## Known issues

- Bokeh accuracy depends on Depth Pro 2's accuracy. Multi-camera input or LiDAR is worth exploring.
- Depth estimation cannot fully separate intermediate edge depths into foreground and background, which can leave the original edge behind. A neural-network separation prototype was tried but not adopted.
- Measuring the original lens's blur (PSF) and solving for a residual kernel to convert it into the target lens's blur was prototyped, but is not currently adopted. The shape of the input lens's blur remains.
- Spectra are estimated from RGB, so saturated colors are more prone to error. A prototype that computes each film layer's exposure directly from sensor values is in progress (unfinished).
- DIR coupler strength is an estimate shared across all negative stocks.

## Licenses

SOLBE is an unofficial [GPLv3](LICENSE) app based on [spektrafilm by Andrea Volpato](https://github.com/andreavolpato/spektrafilm). The film and paper profiles and derived LUTs are licensed under [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt). See [CHANGELOG.txt](CHANGELOG.txt) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details. All trademarks belong to their respective owners; SOLBE is not affiliated with them.

[LaMa](https://github.com/advimman/lama) and [its Core ML conversion by john-rocky (Daisuke Majima)](https://huggingface.co/mlboydaisuke/LaMa-CoreML) are under [Apache 2.0](APACHE-2.0.txt). SOLBE converts the model to FP16, compiles it, and distributes it as an Apple Archive ([source ZIP and checksum](THIRD_PARTY_NOTICES.md#lama)).
