"""Blind adaptive grayscale image denoising."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    uniform_filter,
)


class BlindAdaptiveDenoiser:
    """Detect and suppress impulse and Gaussian noise in grayscale images."""

    def denoise(self, noisy: np.ndarray) -> np.ndarray:
        image = np.asarray(noisy)
        if image.ndim != 2 or image.size == 0:
            raise ValueError("noisy must be a non-empty 2D grayscale image")

        float_image = image.astype(np.float32)
        impulse_mask = self._detect_impulse_candidates(float_image)
        local_median = median_filter(float_image, size=3, mode="reflect")
        repaired = float_image.copy()
        repaired[impulse_mask] = local_median[impulse_mask]

        periodic_stripe = self._detect_periodic_stripe(repaired)
        if periodic_stripe is not None:
            repaired = self._fourier_notch(repaired, periodic_stripe)

        noise_sigma, spatial_axis, sigma_profile = self._estimate_noise_profile(
            repaired
        )
        if noise_sigma < 8.0:
            if periodic_stripe is not None:
                return np.rint(np.clip(repaired, 0, 255)).astype(np.uint8)
            restored = gaussian_filter(
                repaired,
                sigma=float(self._gaussian_radius(noise_sigma)),
                mode="reflect",
            )
        else:
            if spatial_axis is not None and sigma_profile is not None:
                noise_sigma_map = self._expand_noise_profile(
                    sigma_profile, spatial_axis, repaired.shape
                )
            else:
                noise_sigma_map = np.full(repaired.shape, noise_sigma, dtype=np.float32)
            restored = self._detail_adaptive_gaussian(repaired, noise_sigma_map)
            local_wiener = self._local_wiener(repaired, noise_sigma_map)
            blend = 0.25 if spatial_axis is not None else 0.4
            restored = restored * (1.0 - blend) + local_wiener * blend

        return np.rint(np.clip(restored, 0, 255)).astype(np.uint8)

    @staticmethod
    def _detect_periodic_stripe(
        image: np.ndarray,
    ) -> tuple[int, int, float] | None:
        """Find strong periodic stripes using 1D spectra of image projections."""
        best_candidate: tuple[int, int, float] | None = None

        for axis in (0, 1):
            profile = image.mean(axis=axis)
            if profile.size < 32:
                continue

            residual = profile - gaussian_filter1d(profile, sigma=2.0, mode="reflect")
            spectrum = np.abs(np.fft.rfft(residual * np.hanning(profile.size)))
            log_spectrum = np.log(spectrum + 1e-6)
            prominence = log_spectrum - median_filter(
                log_spectrum, size=15, mode="reflect"
            )
            local_maximum = maximum_filter1d(prominence, size=5, mode="reflect")
            min_frequency = 4
            max_frequency = profile.size // 4
            candidates = np.flatnonzero(
                (prominence >= 2.9)
                & (prominence == local_maximum)
                & (np.arange(prominence.size) >= min_frequency)
                & (np.arange(prominence.size) <= max_frequency)
            )
            if candidates.size == 0:
                continue

            frequency_bin = int(candidates[np.argmax(prominence[candidates])])
            candidate = (axis, frequency_bin, float(prominence[frequency_bin]))
            if best_candidate is None or candidate[2] > best_candidate[2]:
                best_candidate = candidate

        return best_candidate

    @staticmethod
    def _fourier_notch(image: np.ndarray, stripe: tuple[int, int, float]) -> np.ndarray:
        """Suppress the symmetric Fourier peaks of an axis-aligned stripe."""
        axis, frequency_bin, _ = stripe
        height, width = image.shape
        centered_rows = np.arange(height) - height // 2
        centered_columns = np.arange(width) - width // 2
        rows, columns = np.meshgrid(centered_rows, centered_columns, indexing="ij")

        if axis == 0:
            centers = ((0, frequency_bin), (0, -frequency_bin))
        else:
            centers = ((frequency_bin, 0), (-frequency_bin, 0))

        notch_mask = np.ones(image.shape, dtype=np.float32)
        radius = 1.5
        for center_row, center_column in centers:
            row_distance = np.abs(rows - center_row)
            column_distance = np.abs(columns - center_column)
            row_distance = np.minimum(row_distance, height - row_distance)
            column_distance = np.minimum(column_distance, width - column_distance)
            distance_squared = row_distance**2 + column_distance**2
            notch_mask *= 1.0 - np.exp(-distance_squared / (2.0 * radius**2))

        spectrum = np.fft.fftshift(np.fft.fft2(image))
        filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * notch_mask))
        return filtered.real.astype(np.float32)

    @staticmethod
    def _detect_impulse_candidates(noisy: np.ndarray) -> np.ndarray:
        local_median = median_filter(noisy, size=3, mode="reflect")
        extreme = (noisy <= 5) | (noisy >= 250)
        deviation = np.abs(noisy - local_median)
        return extreme & (deviation >= 20)

    @staticmethod
    def _haar_diagonal_details(image: np.ndarray) -> np.ndarray:
        height = (image.shape[0] // 2) * 2
        width = (image.shape[1] // 2) * 2
        if height < 2 or width < 2:
            return np.empty((0, 0), dtype=np.float32)

        image = image[:height, :width].astype(np.float32)
        return (
            image[::2, ::2] - image[::2, 1::2] - image[1::2, ::2] + image[1::2, 1::2]
        ) * 0.5

    @staticmethod
    def _robust_sigma(values: np.ndarray) -> float:
        median = np.median(values)
        return float(np.median(np.abs(values - median)) / 0.67448975)

    @classmethod
    def _estimate_noise_profile(
        cls, image: np.ndarray
    ) -> tuple[float, int | None, np.ndarray | None]:
        details = cls._haar_diagonal_details(image)
        if details.size == 0:
            return 0.0, None, None

        global_sigma = cls._robust_sigma(details)
        band_count = min(8, details.shape[0], details.shape[1])
        profiles: list[tuple[np.ndarray, float, float]] = []

        for axis in (0, 1):
            bands = np.array_split(details, band_count, axis=axis)
            profile = np.array([cls._robust_sigma(band) for band in bands])
            positions = np.arange(profile.size, dtype=np.float32)
            centered_positions = positions - positions.mean()
            centered_profile = profile - profile.mean()
            denominator = np.linalg.norm(centered_positions) * np.linalg.norm(
                centered_profile
            )
            correlation = (
                float(np.dot(centered_positions, centered_profile) / denominator)
                if denominator > 0
                else 0.0
            )
            profiles.append((profile, correlation, float(np.ptp(profile))))

        candidate_axes = [
            axis
            for axis, (_, correlation, spread) in enumerate(profiles)
            if global_sigma >= 8.0 and spread >= 8.0 and abs(correlation) >= 0.85
        ]
        if not candidate_axes:
            return global_sigma, None, None

        axis = max(candidate_axes, key=lambda item: profiles[item][2])
        profile = profiles[axis][0]
        positions = np.arange(profile.size, dtype=np.float32)
        fitted_profile = np.polyval(np.polyfit(positions, profile, 1), positions)
        return global_sigma, axis, np.maximum(fitted_profile, 0.0)

    @staticmethod
    def _gaussian_radius(noise_sigma: np.ndarray | float) -> np.ndarray:
        return np.clip(
            0.35 + 0.035 * np.maximum(0.0, noise_sigma - 8.0),
            0.35,
            0.7,
        )

    @staticmethod
    def _expand_noise_profile(
        sigma_profile: np.ndarray, axis: int, shape: tuple[int, int]
    ) -> np.ndarray:
        height, width = shape
        if axis == 0:
            positions = np.linspace(0, sigma_profile.size - 1, height)
            local_sigma = np.interp(
                positions, np.arange(sigma_profile.size), sigma_profile
            )[:, None]
            return np.broadcast_to(local_sigma, shape)

        positions = np.linspace(0, sigma_profile.size - 1, width)
        local_sigma = np.interp(
            positions, np.arange(sigma_profile.size), sigma_profile
        )[None, :]
        return np.broadcast_to(local_sigma, shape)

    @staticmethod
    def _local_wiener(image: np.ndarray, noise_sigma_map: np.ndarray) -> np.ndarray:
        local_mean = uniform_filter(image, size=5, mode="reflect")
        local_second_moment = uniform_filter(image * image, size=5, mode="reflect")
        local_variance = np.maximum(local_second_moment - local_mean * local_mean, 1e-6)
        gain = np.clip(
            1.0 - (1.15 * noise_sigma_map) ** 2 / local_variance,
            0.0,
            1.0,
        )
        return local_mean + gain * (image - local_mean)

    @classmethod
    def _detail_adaptive_gaussian(
        cls, image: np.ndarray, noise_sigma_map: np.ndarray
    ) -> np.ndarray:
        local_mean = uniform_filter(image, size=5, mode="reflect")
        local_second_moment = uniform_filter(image * image, size=5, mode="reflect")
        local_variance = np.maximum(local_second_moment - local_mean * local_mean, 0.0)
        local_signal = np.sqrt(
            np.maximum(local_variance - noise_sigma_map * noise_sigma_map, 0.0)
        )
        activity = local_signal / (local_signal + 2.0 * noise_sigma_map + 1e-3)

        # Smooth more in flat regions and reduce blur near image details.
        base_radius = cls._gaussian_radius(noise_sigma_map)
        target_radius = np.clip(base_radius * (1.5 - activity), 0.3, 1.6)
        radii = np.arange(0.3, 1.61, 0.1, dtype=np.float32)
        filtered = np.stack(
            [
                gaussian_filter(image, sigma=float(radius), mode="reflect")
                for radius in radii
            ],
            axis=0,
        )

        upper = np.searchsorted(radii, target_radius, side="right")
        upper = np.clip(upper, 1, radii.size - 1)
        lower = upper - 1
        lower_radius = radii[lower]
        upper_radius = radii[upper]
        weight = (target_radius - lower_radius) / (upper_radius - lower_radius)

        rows, columns = np.indices(image.shape)
        return (
            filtered[lower, rows, columns] * (1.0 - weight)
            + filtered[upper, rows, columns] * weight
        )
