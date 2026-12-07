# Blind Adaptive Image Denoising: Roadmap and Implementation Notes

## 1. Purpose and Constraints

This project implements a blind grayscale denoiser for four corruption
families:

- Constant-variance additive Gaussian noise.
- Spatially varying Gaussian noise whose strength changes along X or Y.
- Salt-and-pepper impulse noise.
- Mixed Gaussian and salt-and-pepper noise.

At inference time the denoising decision receives only one grayscale NumPy
image. It does not use clean references, filename-based information, the
development manifest, or noise-generation parameters. The runner uses
filenames only for input/output file handling. Clean images and the manifest
are used only for offline development evaluation.

The assignment permits classical Mean, Median, and Gaussian filters and their
combinations. The implementation therefore uses SciPy filters and NumPy
statistics; it does not use a trained model, pretrained weights, or BM3D.

The external runner contract remains unchanged:

- `denoise_image(noisy)` accepts a non-empty 2D grayscale image.
- It returns a grayscale `uint8` array with the same height and width.
- The CLI still accepts `--input-dir` and `--output-dir`.
- Each PNG is saved under its original filename.

## 2. Current Architecture

```mermaid
flowchart TD
    A["CLI: main.py"] --> B["run(input_dir, output_dir)"]
    B --> C["Load PNG and convert to grayscale"]
    C --> D["denoise_image(noisy)"]
    D --> E["BlindAdaptiveDenoiser.denoise(noisy)"]
    E --> F["Validate non-empty 2D input; convert to float32"]
    F --> G["Detect impulse candidates"]
    G --> H["Replace only candidates with a 3x3 local median"]
    H --> I{"Strong periodic stripe peak?"}
    I -->|Yes| J["Apply paired 2D Fourier notch"]
    I -->|No| K["Keep impulse-repaired image"]
    J --> L["Compute 2x2 Haar diagonal details"]
    K --> L
    L --> M["Estimate global sigma and X/Y profiles"]
    M --> N{"Estimated sigma < 8?"}
    N -->|Yes| O{"Fourier notch applied?"}
    O -->|Yes| P["Return Fourier-filtered result"]
    O -->|No| Q["Apply low-radius Gaussian smoothing"]
    N -->|No| R{"Strong monotonic profile?"}
    R -->|No| S["Use a constant sigma map"]
    R -->|Yes| T["Fit profile and expand it over the image"]
    S --> U["Estimate local image activity"]
    T --> U
    U --> V["Detail-adaptive Gaussian estimate"]
    U --> W["Local 5x5 Wiener estimate"]
    V --> X["Blend estimates: 40% constant / 25% spatial"]
    W --> X
    P --> Y["Clip, round, and convert to uint8"]
    Q --> Y
    X --> Y
    Y --> Z["Save grayscale PNG with original name"]
```

The inference path is intentionally separate from offline evaluation. The
development manifest and clean references do not appear in the diagram because
they are never inputs to `BlindAdaptiveDenoiser`.

## 3. Development Roadmap

### Stage 1 — Impulse-noise candidates

**Goal:** Identify isolated salt-and-pepper-like outliers without filtering
every pixel in the image.

The detector computes a 3x3 median image, then flags a pixel only when both
conditions hold:

1. Its intensity is near an endpoint: `<= 5` or `>= 250`.
2. Its absolute deviation from the local median is at least `20`.

The result is a Boolean mask. A `True` value means “candidate,” not proof that
the pixel is noise. A real isolated black or white detail can also satisfy the
test. The thresholds are suitable for the 8-bit development images and were
checked offline against the salt-and-pepper samples.

**Why a local median?** A median is robust to a few extreme observations in its
window. It gives a more stable local reference than the arithmetic mean when a
window contains an impulse.

**Why replace only masked pixels?** Applying median filtering to the entire
image can erase thin lines, corners, and texture. The current pipeline copies
the image and replaces only candidates with their corresponding 3x3 median
values.

**Offline result:** On the six pure salt-and-pepper images, the initial
candidate detector reached pooled precision `0.999`, recall `0.993`, and F1
`0.996`. The reference mask was derived from noisy-versus-clean differences
for evaluation only. Pixels changed to the same value they already had cannot
be identified from that difference mask.

### Stage 2 — Periodic-stripe detection and Fourier notch

**Goal:** Route strong, axis-aligned periodic stripes to the Fourier domain
without changing the existing path for other inputs.

After impulse candidates are repaired, the detector averages the image along
each axis to form one-dimensional projections. A small Gaussian trend is
removed from each projection and a Hann window reduces spectral leakage. The
real FFT magnitude is converted to log scale; a 15-bin median background is
subtracted to estimate local peak prominence. A candidate must be a local
maximum, have prominence of at least `2.9`, and lie between frequency bins `4`
and one quarter of the projection length.

If a peak qualifies, its symmetric pair is attenuated in the shifted 2D FFT by
Gaussian-shaped notch masks with a radius of `1.5` frequency bins. The inverse
FFT gives the filtered image. The noise estimator then checks the residual:
when estimated sigma is below `8`, the Fourier result is returned directly;
otherwise the existing adaptive Gaussian/Wiener path processes the residual.

The detector is intentionally conservative and currently targets strong
horizontal or vertical periodic stripes. It is not a general periodic-noise
classifier. On the existing 24 Development and 24 generated test images, no
Fourier route was selected and outputs remained byte-identical to the
pre-Fourier implementation. Synthetic stripe tests activated both axis routes
and showed substantial PSNR improvements. Natural repetitive textures can
still resemble periodic noise, so the threshold should be assessed on
independent data before being lowered.

### Stage 3 — Gaussian-noise estimation

**Goal:** Estimate Gaussian noise strength from the noisy image without
mistaking all high-frequency image structure for noise.

The implementation forms an orthonormal 2x2 Haar diagonal detail coefficient:

```text
HH = (top_left - top_right - bottom_left + bottom_right) / 2
```

For independent Gaussian pixel noise with standard deviation `sigma`, this
coefficient has the same standard deviation: the four weights have squared
sum equal to one. The clean image can still contribute detail energy, so the
estimate is robust rather than a plain standard deviation.

The robust estimate is the median absolute deviation:

```text
sigma_hat = median(abs(HH - median(HH))) / 0.67448975
```

`0.67448975` is the median absolute deviation of a unit normal distribution.
Dividing by it makes MAD a consistent Gaussian standard-deviation estimate
under the normal-noise assumption. Using MAD reduces the effect of strong
edges and outliers, but natural texture can still bias the estimate.

Impulse candidates are replaced before this estimate is computed. This
prevents detected extreme pixels from dominating the high-frequency statistics.

### Stage 4 — Spatial variation and direction

**Goal:** Detect a monotonic change in Gaussian-noise strength along one image
axis and estimate its direction.

The Haar detail coefficients are split into up to eight bands along each axis:

- Axis `0` corresponds to rows, or Y.
- Axis `1` corresponds to columns, or X.

MAD sigma is computed independently for every band. For each axis, the code
measures:

- The profile spread: maximum band estimate minus minimum band estimate.
- The correlation between band position and estimated sigma.

An axis is considered spatially varying only if all three development-tuned
conditions hold:

- Global estimated sigma is at least `8`.
- Profile spread is at least `8`.
- Absolute profile-position correlation is at least `0.85`.

If both axes qualify, the axis with the larger spread is selected. A linear
least-squares fit smooths the band profile. A positive fitted slope means the
estimated noise grows along the selected axis; a negative slope means it
decreases. The fitted profile becomes a per-row or per-column noise map.

These are practical decision thresholds, not universal statistical constants.
The development set showed clear monotonic profiles for its spatial Gaussian
examples and small band fluctuations for its constant-noise examples.

### Stage 5 — Adaptive Gaussian filtering

**Goal:** Remove more Gaussian noise in flat regions while preserving detail
near edges and texture.

The base Gaussian-filter radius is mapped from an estimated noise sigma:

```text
base_radius = clip(0.35 + 0.035 * max(0, sigma_hat - 8), 0.35, 0.7)
```

For low estimated sigma (`< 8`), the pipeline uses this conservative global
radius directly. This preserves the strong salt-and-pepper result while still
applying a small amount of smoothing after impulse repair.

For higher estimated sigma, the algorithm first estimates local activity with
a 5x5 uniform filter:

```text
local_variance = E[x^2] - E[x]^2
local_signal = sqrt(max(local_variance - local_noise_sigma^2, 0))
activity = local_signal / (local_signal + 2 * local_noise_sigma + 0.001)
```

Subtracting estimated noise variance gives an approximate measure of local
image structure. `activity` is near zero in flat, noise-dominated areas and
larger near details. The target radius is:

```text
target_radius = clip(base_radius * (1.5 - activity), 0.3, 1.6)
```

Thus, flat regions receive a larger radius and high-activity regions receive a
smaller radius. When spatial noise is detected, `local_noise_sigma` comes from
the fitted X/Y profile; otherwise it is the global sigma estimate.

The code computes Gaussian-filtered versions at radii from `0.3` to `1.6` in
steps of `0.1`. For each pixel it linearly interpolates between the two
responses surrounding that pixel's target radius. This approximates a
spatially varying Gaussian blur using the permitted classical Gaussian filter.

For estimated sigma values of at least `8`, the adaptive Gaussian estimate is
combined with a local Wiener estimate. The Wiener estimate uses the same 5x5
neighborhood to calculate local mean and variance:

```text
gain = clip(1 - (1.15 * local_noise_sigma)^2 / local_variance, 0, 1)
wiener = local_mean + gain * (repaired_pixel - local_mean)
```

The local Wiener result contributes `40%` when the estimated noise is
approximately constant, and `25%` when a spatial profile is detected. The
remaining weight is assigned to the detail-adaptive Gaussian estimate. The
blend is skipped in the low-noise path, which preserves the conservative
Gaussian behavior used after impulse repair.

### Stage 6 — Output contract and runner integration

After filtering, values are clipped to `[0, 255]`, rounded, and converted to
`uint8`. The runner checks that the result shape matches the input and saves it
as grayscale using the original filename.

The implementation was moved into the `BlindAdaptiveDenoiser` class in
`denoiser.py`. `main.py` retains the `denoise_image` function as a compatibility
wrapper, so the runner and CLI do not need to know about the internal class.

## 4. Code Map

### `denoiser.py`

- `BlindAdaptiveDenoiser.denoise`: validates the input, repairs detected
  impulses, estimates noise, chooses a filtering path, and returns `uint8`.
- `_detect_impulse_candidates`: applies endpoint and local-median deviation
  tests to identify impulse candidates.
- `_detect_periodic_stripe` and `_fourier_notch`: route strong axis-aligned
  stripe peaks through a paired 2D Fourier notch filter.
- `_haar_diagonal_details` and `_robust_sigma`: compute Haar details and a
  robust Gaussian noise estimate.
- `_estimate_noise_profile`: estimates global sigma and checks for monotonic
  variation along X or Y.
- `_expand_noise_profile`: interpolates a fitted profile into a per-pixel map.
- `_detail_adaptive_gaussian`: filters at candidate Gaussian scales and blends
  the nearest responses per pixel.
- `_local_wiener`: computes the local mean/variance estimate blended for
  stronger noise.

### `main.py`

- `denoise_image`: preserves the starter function interface and delegates to
  `BlindAdaptiveDenoiser`.
- `run`: loads PNGs as grayscale, checks output dimensions, and writes matching
  filenames.
- `main`: defines the `--input-dir` and `--output-dir` command-line interface.

## 5. Evaluation Results

All reported metrics below are offline PSNR measurements. Clean references are
used only by the evaluation script; the inference path remains blind.

Current results on the 24 development inputs:

- Salt-and-pepper: mean PSNR `36.643 dB`.
- Gaussian: mean PSNR `29.560 dB`.
- Spatial Gaussian: mean PSNR `29.174 dB`.
- Mixed: mean PSNR `30.589 dB`.
- Equal-weight mean family PSNR: `31.492 dB`.

The generated `noisy_test` set reached an equal-weight family mean of
`31.655 dB` (Gaussian `29.853`, salt-and-pepper `36.697`, mixed `30.815`, and
spatial Gaussian `29.255 dB`). It reuses the clean development images, so this
is a repeatable stress test rather than independent holdout evidence.

Validation also confirmed:

- All 24 development PNGs are processed.
- Output images remain grayscale and preserve their dimensions.
- The output filenames match the input filenames.
- The Fourier detector selects no samples from either existing 24-image
  dataset; their denoised pixels remain byte-identical to the prior version.

## 6. Files and Responsibilities

- [`main.py`](./main.py): Stable runner, CLI, and `denoise_image` entry point.
- [`denoiser.py`](./denoiser.py): Object-oriented denoising implementation.
- [`tools/metrics.py`](./tools/metrics.py): Offline PSNR/SSIM evaluation helper.
- [`requirements.txt`](./requirements.txt): pip-compatible runtime dependencies.
- [`development/noisy_test/generate_noisy_test.py`](./development/noisy_test/generate_noisy_test.py):
  reproducible generator for the supplementary stress-test images.
- [`development/noisy_test/test_manifest.csv`](./development/noisy_test/test_manifest.csv):
  generated test image metadata and clean-reference mapping.
- [`development/development_manifest.csv`](./development/development_manifest.csv):
  Offline pairing and noise metadata; never read by the inference path.
- `development/clean/`: Offline references; never read by the inference path.
- `development/noisy/`: Development inputs used for testing.

## 7. Limitations and Next Steps

- The 24 development samples are a small tuning set; thresholds may not
  generalize perfectly to hidden images.
- Natural textures can inflate robust high-frequency sigma estimates.
- The impulse detector focuses on near-endpoint outliers and can miss impulses
  that are not close to black or white.
- Spatial variation is assumed to be approximately monotonic along one axis.
  Complex two-dimensional variance fields are outside the current model.
- The adaptive Gaussian response is an approximation based on blending a
  finite set of Gaussian filters.
- The generated stress-test set reuses the clean development images; neither
  local set predicts hidden-test performance.

Recommended follow-up work is to test held-out development splits, inspect
false impulse detections near thin edges, and check the noise estimator on
images with unusually strong texture before changing the fixed thresholds.
