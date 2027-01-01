#!/usr/bin/env python3
"""Export Spektrafilm color tables, spectral LUTs, bundled profiles/filters,
and regression baseline fixtures for the iOS SpektrafilmCore SwiftPM package.

Run with:
    uv run --project spektrafilm-0.3.3 --python 3.13 python ios/Scripts/export_color_tables.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

def export_arctic(path: Path) -> None:
    data = path.read_bytes()
    # Pinned NumPy v1 file, 128-byte header followed by contiguous little-endian FP16.
    if hashlib.sha256(data).hexdigest() != "cf5b3dafad6470cdd3981038149374c967820654b94142332808681d364083a6":
        raise ValueError("Unexpected Arctic 2026 beta 04 reflectance table")
    target = Path(__file__).resolve().parents[1] / "Packages/SpektrafilmCore/Sources/SpektrafilmCore/Resources"
    (target / "arctic2026beta04_spectra.bin").write_bytes(struct.pack("<4sIII", b"AR04", 192, 192, 81) + data[128:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arctic", type=Path)
    args = parser.parse_args()
    if args.arctic:
        export_arctic(args.arctic)
        raise SystemExit


import colour
import numpy as np

from spektrafilm.config import (
    SPECTRAL_SHAPE,
    STANDARD_OBSERVER_CMFS,
    STANDARD_OBSERVER_LMS,
)
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.runtime.params_builder import digest_params, init_params
from spektrafilm.runtime.process import simulate
from spektrafilm.utils.spectral_upsampling import MALLETT2019_BASIS


REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "spektrafilm-0.3.3"
DATA_DIR = PYTHON_ROOT / "src" / "spektrafilm" / "data"
CORE_DIR = REPO_ROOT / "ios" / "Packages" / "SpektrafilmCore"
RESOURCES_DIR = CORE_DIR / "Sources" / "SpektrafilmCore" / "Resources"
FIXTURES_DIR = CORE_DIR / "Tests" / "SpektrafilmCoreTests" / "Fixtures"

BASE_ILLUMINANTS = [
    "D50",
    "D55",
    "D65",
    "T",
    "K75P",
    "TH-KG3",
    "TH-KG3-L",
    "E",
    "A",
    "D75",
]

COLOR_SPACE_NAMES = [
    "sRGB",
    "Display P3",
    "ProPhoto RGB",
    "ITU-R BT.2020",
    "ACES2065-1",
    "ACEScg",
]

REGRESSION_CASES = [
    {
        "case_id": "print_rgb_portra_endura_gray_ramp16",
        "film_profile": "kodak_portra_400",
        "print_profile": "kodak_portra_endura",
        "image_recipe": "gray_ramp_16",
        "output_mode": "print_rgb",
        "taps_collect": None,
    },
    {
        "case_id": "negative_density_portra_endura_gray_ramp16",
        "film_profile": "kodak_portra_400",
        "print_profile": "kodak_portra_endura",
        "image_recipe": "gray_ramp_16",
        "output_mode": "negative_density",
        "taps_collect": "cmy_film",
    },
    {
        "case_id": "film_raw_portra_endura_gray_ramp16",
        "film_profile": "kodak_portra_400",
        "print_profile": "kodak_portra_endura",
        "image_recipe": "gray_ramp_16",
        "output_mode": "film_raw",
        "taps_collect": "log_e_film",
    },
    {
        "case_id": "print_rgb_fuji_crystal_gray_ramp16",
        "film_profile": "fujifilm_pro_400h",
        "print_profile": "fujifilm_crystal_archive_typeii",
        "image_recipe": "gray_ramp_16",
        "output_mode": "print_rgb",
        "taps_collect": None,
    },
    {
        "case_id": "print_rgb_portra_endura_green_patch8",
        "film_profile": "kodak_portra_400",
        "print_profile": "kodak_portra_endura",
        "image_recipe": "green_patch_8",
        "output_mode": "print_rgb",
        "taps_collect": None,
    },
]


def _collect_profile_illuminants(profiles_dir: Path) -> list[str]:
    names: set[str] = set()
    for profile_path in sorted(profiles_dir.glob("*.json")):
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        info = payload.get("info", {})
        for key in ("reference_illuminant", "viewing_illuminant"):
            val = info.get(key)
            if isinstance(val, str) and val:
                names.add(val)
    return sorted(names)


def export_spectral_tables() -> None:
    profiles_dir = DATA_DIR / "profiles"
    all_illuminants = sorted(set(BASE_ILLUMINANTS) | set(_collect_profile_illuminants(profiles_dir)))

    illuminants_dict: dict[str, list[float]] = {}
    for name in all_illuminants:
        spectrum = np.asarray(standard_illuminant(name), dtype=np.float64)
        if spectrum.shape != (81,):
            raise ValueError(f"Expected 81 values for illuminant {name}, got {spectrum.shape}")
        illuminants_dict[name] = spectrum.tolist()

    color_spaces_dict: dict[str, dict] = {}
    for cs_name in COLOR_SPACE_NAMES:
        cs = colour.RGB_COLOURSPACES[cs_name]
        color_spaces_dict[cs_name] = {
            "matrix_RGB_to_XYZ": np.asarray(cs.matrix_RGB_to_XYZ, dtype=np.float64).tolist(),
            "matrix_XYZ_to_RGB": np.asarray(cs.matrix_XYZ_to_RGB, dtype=np.float64).tolist(),
            "whitepoint_xy": [float(cs.whitepoint[0]), float(cs.whitepoint[1])],
            "whitepoint_name": str(cs.whitepoint_name),
        }

    payload = {
        "wavelengths": np.asarray(SPECTRAL_SHAPE.wavelengths, dtype=np.float64).tolist(),
        "cmfs_cie1931_2deg": np.asarray(STANDARD_OBSERVER_CMFS.values, dtype=np.float64).tolist(),
        "lms_stockman_sharpe_2deg": np.asarray(STANDARD_OBSERVER_LMS.values, dtype=np.float64).tolist(),
        "mallett2019_basis": np.asarray(MALLETT2019_BASIS.values, dtype=np.float64).tolist(),
        "illuminants": illuminants_dict,
        "color_spaces": color_spaces_dict,
    }

    out_path = RESOURCES_DIR / "spectral_tables.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, {len(all_illuminants)} illuminants)")


def export_hanatos2025_spectra() -> None:
    npy_path = DATA_DIR / "luts" / "spectral_upsampling" / "irradiance_xy_tc.npy"
    arr = np.load(npy_path)
    if arr.ndim != 3 or arr.shape[2] != 81:
        raise ValueError(f"Unexpected irradiance_xy_tc.npy shape: {arr.shape}")
    arr_f16 = np.ascontiguousarray(arr, dtype="<f2")
    width, height, channels = arr_f16.shape

    out_path = RESOURCES_DIR / "hanatos2025_spectra.bin"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIII", b"HS25", width, height, channels)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(arr_f16.tobytes(order="C"))
    print(
        f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, "
        f"shape=({width}, {height}, {channels}), dtype=float16)"
    )


def copy_profiles_and_filters() -> None:
    src_profiles = DATA_DIR / "profiles"
    dst_profiles = RESOURCES_DIR / "profiles"
    if dst_profiles.exists():
        shutil.rmtree(dst_profiles)
    shutil.copytree(src_profiles, dst_profiles)
    profile_count = len(list(dst_profiles.glob("*.json")))
    print(f"Copied {profile_count} profiles to {dst_profiles}")

    src_filters = DATA_DIR / "filters"
    dst_filters = RESOURCES_DIR / "filters"
    if dst_filters.exists():
        shutil.rmtree(dst_filters)
    shutil.copytree(src_filters, dst_filters)
    filter_files = [p for p in dst_filters.rglob("*") if p.is_file()]
    print(f"Copied {len(filter_files)} filter files to {dst_filters}")


def _build_case_image(image_recipe: str) -> np.ndarray:
    if image_recipe == "gray_ramp_16":
        ramp = np.linspace(0.01, 1.0, 16)
        image = np.ones((16, 16, 3), dtype=np.float64)
        image *= ramp[None, :, None]
        return image
    if image_recipe == "green_patch_8":
        patch = np.array([0.05, 0.40, 0.05], dtype=np.float64)
        return np.tile(patch[None, None, :], (8, 8, 1))
    raise KeyError(f"Unknown image recipe: {image_recipe}")


def _make_fast_test_params(film_profile: str, print_profile: str):
    params = init_params(film_profile=film_profile, print_profile=print_profile)
    params.debug.deactivate_spatial_effects = True
    params.debug.deactivate_stochastic_effects = True
    # The stored NPZ baselines were rendered with the adaptation surface off.
    params.settings.apply_hanatos2025_adaptation_surface = False
    params.settings.use_enlarger_lut = False
    params.settings.use_scanner_lut = False
    params.io.upscale_factor = 1.0
    params.io.crop = False
    params.camera.auto_exposure = False
    params.camera.exposure_compensation_ev = 0.0
    return digest_params(params)


def _serialize_fast_params(params) -> dict:
    return {
        "film_profile": params.film.info.stock,
        "print_profile": params.print.info.stock,
        "input_color_space": params.io.input_color_space,
        "input_cctf_decoding": params.io.input_cctf_decoding,
        "output_color_space": params.io.output_color_space,
        "output_cctf_encoding": params.io.output_cctf_encoding,
        "input_gamut_compress": {
            "active": params.io.input_gamut_compress.active,
            "algorithm": params.io.input_gamut_compress.algorithm,
            "knee": list(params.io.input_gamut_compress.knee),
        },
        "output_gamut_compress": {
            "algorithm": params.io.output_gamut_compress.algorithm,
            "knee": list(params.io.output_gamut_compress.knee),
            "lightness_compression": (
                list(params.io.output_gamut_compress.lightness_compression)
                if params.io.output_gamut_compress.lightness_compression is not None
                else None
            ),
        },
        "upscale_factor": float(params.io.upscale_factor),
        "crop": bool(params.io.crop),
        "scan_film": bool(params.io.scan_film),
        "auto_exposure": bool(params.camera.auto_exposure),
        "exposure_compensation_ev": float(params.camera.exposure_compensation_ev),
        "film_format_mm": float(params.camera.film_format_mm),
        "enlarger_illuminant": params.enlarger.illuminant,
        "print_exposure": float(params.enlarger.print_exposure),
        "print_exposure_compensation": bool(params.enlarger.print_exposure_compensation),
        "normalize_print_exposure": bool(params.enlarger.normalize_print_exposure),
        "c_filter_neutral": float(params.enlarger.c_filter_neutral),
        "m_filter_neutral": float(params.enlarger.m_filter_neutral),
        "y_filter_neutral": float(params.enlarger.y_filter_neutral),
        "y_filter_shift": float(params.enlarger.y_filter_shift),
        "m_filter_shift": float(params.enlarger.m_filter_shift),
        "rgb_to_raw_method": params.settings.rgb_to_raw_method,
        "apply_hanatos2025_adaptation_window": bool(params.settings.apply_hanatos2025_adaptation_window),
        "apply_hanatos2025_adaptation_surface": bool(params.settings.apply_hanatos2025_adaptation_surface),
        "spectral_gaussian_blur": float(params.settings.spectral_gaussian_blur),
        "use_enlarger_lut": bool(params.settings.use_enlarger_lut),
        "use_scanner_lut": bool(params.settings.use_scanner_lut),
        "deactivate_spatial_effects": bool(params.debug.deactivate_spatial_effects),
        "deactivate_stochastic_effects": bool(params.debug.deactivate_stochastic_effects),
        "dir_couplers_active": bool(params.film_render.dir_couplers.active),
        "dir_couplers_amount": float(params.film_render.dir_couplers.amount),
        "dir_couplers_gamma_samelayer_rgb": list(params.film_render.dir_couplers.gamma_samelayer_rgb),
        "dir_couplers_gamma_interlayer_r_to_gb": list(params.film_render.dir_couplers.gamma_interlayer_r_to_gb),
        "dir_couplers_gamma_interlayer_g_to_rb": list(params.film_render.dir_couplers.gamma_interlayer_g_to_rb),
        "dir_couplers_gamma_interlayer_b_to_rg": list(params.film_render.dir_couplers.gamma_interlayer_b_to_rg),
        "glare_active": bool(params.print_render.glare.active),
        "glare_percent": float(params.print_render.glare.percent),
        "glare_roughness": float(params.print_render.glare.roughness),
        "taps_collect": params.taps.collect,
    }


def export_baselines() -> None:
    baselines_dir = PYTHON_ROOT / "tests" / "baselines"
    exported_cases = []

    for case in REGRESSION_CASES:
        case_id = case["case_id"]
        npz_path = baselines_dir / f"{case_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing baseline file: {npz_path}")

        npz_data = np.load(npz_path)
        expected_output = np.asarray(npz_data["output"], dtype=np.float64)
        input_image = _build_case_image(case["image_recipe"])

        params = _make_fast_test_params(case["film_profile"], case["print_profile"])
        if case["taps_collect"] is not None:
            params.taps.collect = case["taps_collect"]

        np.random.seed(0)
        live_output = np.asarray(simulate(input_image, params), dtype=np.float64)
        if live_output.shape != expected_output.shape:
            raise ValueError(
                f"{case_id}: live_python_output shape {live_output.shape} != expected {expected_output.shape}"
            )

        exported_cases.append(
            {
                "case_id": case_id,
                "film_profile": case["film_profile"],
                "print_profile": case["print_profile"],
                "image_recipe": case["image_recipe"],
                "output_mode": case["output_mode"],
                "taps_collect": case["taps_collect"],
                "width": int(input_image.shape[1]),
                "height": int(input_image.shape[0]),
                "channels": int(input_image.shape[2]),
                "input_rgb": input_image.reshape(-1).tolist(),
                "expected_output": expected_output.reshape(-1).tolist(),
                "live_python_output": live_output.reshape(-1).tolist(),
                "expected_shape": list(expected_output.shape),
                "rtol": 1.5e-3,
                "atol": 1e-6,
                "params": _serialize_fast_params(params),
            }
        )

    out_path = FIXTURES_DIR / "baselines.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"cases": exported_cases}, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_path} ({len(exported_cases)} cases, {out_path.stat().st_size:,} bytes)")


def main() -> None:
    export_spectral_tables()
    export_hanatos2025_spectra()
    copy_profiles_and_filters()
    export_baselines()


if __name__ == "__main__":
    main()
