#!/usr/bin/env python3
"""Generate a reproducible noisy test set from the development clean images."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
FAMILIES = ("gaussian", "salt_pepper", "mixed", "spatial_gaussian")
CASES = {
    "gaussian": [{"sigma": sigma} for sigma in (7, 11, 15, 19, 23, 28)],
    "salt_pepper": [
        {"amount": amount} for amount in (0.03, 0.06, 0.09, 0.12, 0.15, 0.18)
    ],
    "mixed": [
        {"sigma": sigma, "amount": amount}
        for sigma, amount in (
            (6, 0.02),
            (9, 0.04),
            (12, 0.05),
            (15, 0.03),
            (18, 0.06),
            (10, 0.08),
        )
    ],
    "spatial_gaussian": [
        {
            "sigma_min": low,
            "sigma_max": high,
            "axis": axis,
            "reverse": reverse,
        }
        for low, high, axis, reverse in (
            (3, 20, "x", False),
            (5, 24, "y", True),
            (4, 27, "x", True),
            (6, 30, "y", False),
            (2, 22, "y", True),
            (5, 32, "x", False),
        )
    ],
}


def add_noise(
    image: np.ndarray, family: str, parameters: dict, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32)

    if family == "gaussian":
        noisy += rng.normal(0, parameters["sigma"], image.shape)
    elif family == "salt_pepper":
        _apply_salt_pepper(noisy, rng, parameters["amount"])
    elif family == "mixed":
        noisy += rng.normal(0, parameters["sigma"], image.shape)
        _apply_salt_pepper(noisy, rng, parameters["amount"])
    elif family == "spatial_gaussian":
        height, width = image.shape
        axis_length = width if parameters["axis"] == "x" else height
        sigma_line = np.linspace(
            parameters["sigma_min"], parameters["sigma_max"], axis_length
        )
        if parameters["reverse"]:
            sigma_line = sigma_line[::-1]
        sigma_map = (
            np.broadcast_to(sigma_line[np.newaxis, :], image.shape)
            if parameters["axis"] == "x"
            else np.broadcast_to(sigma_line[:, np.newaxis], image.shape)
        )
        noisy += rng.normal(0, sigma_map, image.shape)
    else:
        raise ValueError(f"Unknown noise family: {family}")

    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _apply_salt_pepper(
    image: np.ndarray, rng: np.random.Generator, amount: float
) -> None:
    mask = rng.random(image.shape) < amount
    salt = rng.random(image.shape) < 0.5
    image[mask & salt] = 255
    image[mask & ~salt] = 0


def generate(clean_dir: Path, noisy_dir: Path, manifest_path: Path) -> int:
    clean_paths = sorted(clean_dir.glob("*.png"))
    if not clean_paths:
        raise FileNotFoundError(f"No clean PNG images found in {clean_dir}")

    noisy_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    family_counts = {family: 0 for family in FAMILIES}

    for index, clean_path in enumerate(clean_paths):
        family = FAMILIES[index % len(FAMILIES)]
        case_index = family_counts[family]
        parameters = CASES[family][case_index % len(CASES[family])]
        family_counts[family] += 1
        seed = 41001 + index
        output_name = f"T{index + 1:03d}.png"

        with Image.open(clean_path) as source:
            clean = np.asarray(source.convert("L"), dtype=np.uint8)
        noisy = add_noise(clean, family, parameters, seed)
        Image.fromarray(noisy, mode="L").save(noisy_dir / output_name)

        rows.append(
            {
                "input_file": output_name,
                "clean_file": f"../clean/{clean_path.name}",
                "noise_family": family,
                "parameters": json.dumps(parameters, separators=(",", ":")),
                "seed": seed,
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8-sig") as manifest:
        writer = csv.DictWriter(
            manifest,
            fieldnames=(
                "input_file",
                "clean_file",
                "noise_family",
                "parameters",
                "seed",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=ROOT.parent / "clean",
        help="Directory containing the clean grayscale source PNGs.",
    )
    parser.add_argument(
        "--noisy-dir",
        type=Path,
        default=ROOT / "noisy",
        help="Directory where generated noisy PNGs will be saved.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "test_manifest.csv",
        help="Path for the generated CSV manifest.",
    )
    args = parser.parse_args()
    count = generate(args.clean_dir, args.noisy_dir, args.manifest)
    print(f"Generated {count} noisy images and manifest.")


if __name__ == "__main__":
    main()
