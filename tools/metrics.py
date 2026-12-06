#!/usr/bin/env python3
"""PSNR utilities for the denoising assignment."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64)


def mse(
    reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None
) -> float:
    if reference.shape != estimate.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} versus {estimate.shape}")
    squared_error = (reference - estimate) ** 2
    if mask is not None:
        if mask.shape != reference.shape:
            raise ValueError("Mask shape does not match the images")
        selected = squared_error[mask > 0]
        if selected.size == 0:
            raise ValueError("Mask contains no selected pixels")
        return float(np.mean(selected))
    return float(np.mean(squared_error))


def psnr(
    reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None
) -> float:
    error = mse(reference, estimate, mask)
    if error == 0:
        return math.inf
    return 10.0 * math.log10((255.0**2) / error)


## SSIM Core


def _ssim(
    reference: np.ndarray,
    estimate: np.ndarray,
    window: str = "uniform",
    window_size: int = 7,
    sigma: float = 1.5,
) -> float:
    if reference.shape != estimate.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} versus {estimate.shape}")
    if reference.ndim != 2:
        raise ValueError("SSIM is only defined for 2D grayscale images")

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    if window == "uniform":

        def filter_fn(image):
            return uniform_filter(
                image,
                size=window_size,
                mode="reflect",
            )
    elif window == "gaussian":

        def filter_fn(image):
            return gaussian_filter(
                image,
                sigma=sigma,
                mode="reflect",
            )
    else:
        raise ValueError(f"Unknown window type: {window}")
    mu_x = filter_fn(reference)
    mu_y = filter_fn(estimate)
    mu_x_sq = mu_x**2
    mu_y_sq = mu_y**2
    mu_xy = mu_x * mu_y
    sigma_x_sq = filter_fn(reference**2) - mu_x_sq
    sigma_y_sq = filter_fn(estimate**2) - mu_y_sq
    sigma_xy = filter_fn(reference * estimate) - mu_xy

    sigma_x_sq = np.maximum(sigma_x_sq, 0)
    sigma_y_sq = np.maximum(sigma_y_sq, 0)

    luminance = (2 * mu_xy + c1) / (mu_x_sq + mu_y_sq + c1)
    contrast_structure = (2 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = luminance * contrast_structure
    return float(np.mean(ssim_map))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("estimate", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument(
        "--ssim", action="store_true", help="Calculate SSIM in addition to PSNR"
    )
    parser.add_argument(
        "--window", type=str, default="uniform", choices=["uniform", "gaussian"]
    )
    parser.add_argument("--window_size", type=int, default=7)
    args = parser.parse_args()

    reference = read_gray(args.reference)
    estimate = read_gray(args.estimate)
    mask = read_gray(args.mask) if args.mask else None
    print(f"PSNR = {psnr(reference, estimate, mask):.6f} dB")
    if args.ssim:
        print(f"SSIM = {_ssim(reference, estimate, window=args.window):.6f}")


if __name__ == "__main__":
    main()
