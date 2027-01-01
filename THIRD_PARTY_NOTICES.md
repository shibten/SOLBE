# Third-party notices

## Film engine and bundled data

SOLBE is an independent Swift and Metal adaptation of [spektrafilm 0.3.3 by Andrea Volpato](https://github.com/andreavolpato/spektrafilm). The app code is under [GPLv3](LICENSE). The 28 film and paper profiles and their direct derivatives, including LUTs, are [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt). Keep the attribution, license and [change record](CHANGELOG.txt) with them.

The build uses the checked-in resources in `ios/Packages/SpektrafilmCore/Sources/SpektrafilmCore/Resources`. Optional regeneration with `ios/Scripts/export_color_tables.py` needs the upstream source and test baselines in `spektrafilm-0.3.3/` at the project root. That checkout is not included.

- `FilmGranularityTable.swift` cites manufacturer data sheets for 48 µm RMS granularity values and curves. For some stocks it estimates RMS from Print Grain Index using the slope in [Kane & Cookingham, IS&T PICS 1998, Eq. 4](https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1998/PICS-0-43/628.pdf).
- `GamutCompression.swift` uses [Oklab by Björn Ottosson](https://bottosson.github.io/posts/oklab/) for perceptual gamut mapping.
- `hanatos2025_spectra.bin` is an FP16 conversion of `data/luts/spectral_upsampling/irradiance_xy_tc.npy` from spektrafilm. Thanks to [Hanatos](https://github.com/hanatos) for the spectral reconstruction data and method.
- `arctic2026beta04_spectra.bin` repackages the FP16 `src/spektrafilm/data/luts/spectral_upsampling/arctic2026beta04_reflectance_xy_tc.npy` from [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea Volpato, `experimental` branch commit `28bf883`, in a GPLv3 repository without separate upstream redistribution terms.
- `filters/` comes from spektrafilm, including Durst Digital Light, [Edmund Optics](https://www.edmundoptics.com/f/additive-and-subtractive-dichroic-color-filters/11985/), Thorlabs, [Schott glass via Newport](https://www.newport.com/f/heat-absorbing-glass-filters), Canon transmission via [Lensrentals](https://www.lensrentals.com/blog/2018/03/a-geek-of-many-colors-adventures-in-spectrometry/) and neutral print filters.
- `spectral_tables.json` combines spektrafilm and [Colour](https://github.com/colour-science/colour) data, including CIE 1931 2° functions, Stockman–Sharpe 2° fundamentals, Mallett–Yuksel (2019) basis spectra, illuminants and RGB matrices. Colour's BSD 3-Clause notice follows below.
- Separate redistribution terms for Hanatos data, Arctic 2026 (beta) data, individual filter curves and underlying scientific datasets have not been independently confirmed. The profile license should not be assumed to cover all these datasets.

## Lens generation

`hc_prescriptions.py` documents the optical prescriptions from US 2012/0063011 example 1, US 2001/0050819 example 3 and US 2002/0075570 example 1, with scale and aperture estimates from HC specifications. OHARA dispersion coefficients come from [refractiveindex.info](https://github.com/polyanskiy/refractiveindex.info-database) (CC0). No manufacturer lens files are included. All marks belong to their owners. The project is unaffiliated with these companies.

## LaMa

[LaMa by Suvorov et al.](https://github.com/advimman/lama) and the [Core ML conversion by john-rocky (Daisuke Majima)](https://huggingface.co/mlboydaisuke/LaMa-CoreML) are under [Apache 2.0](APACHE-2.0.txt). Input `LaMa.mlpackage.zip` is 196,237,256 bytes with SHA-256 `b57b8451a1a86c00aea52d75230fb5f49d3076eec67403192758c9d2b59c0e69`. All 457 learned tensors matched the reference conversion. The exact original training checkpoint has not been confirmed.

SOLBE's `convert_lama_fp16.py` converts the package to FP16 with 63 tensors retained as FP32. The compiled model is packaged as `lama_w1.aar`, a separate release download. No weights are in this source tree. Keep this notice and the full Apache license with any distribution of the archive.

## Depth Pro 2

[Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) weights and converted derivatives are restricted to non-commercial research under the [Apple Machine Learning Research Model license](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL). Only conversion tools are included. Apple's source code has its own separate license.

## Colour license

Copyright 2013 Colour Developers

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE
