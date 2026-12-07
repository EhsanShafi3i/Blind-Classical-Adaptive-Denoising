# Blind Classical Image Denoising

An automatic grayscale image denoiser combining classical spatial filters
with a Fourier-domain route for strong periodic stripes. It detects impulse
noise, estimates Gaussian noise from the input image, and adapts its filtering
to local image detail and spatial noise variation.

## Features

- Processes each image independently; no filename-based decisions or network
  access at inference time.
- Supports 8-bit grayscale PNG input and preserves each image's dimensions and
  filename.
- Handles salt-and-pepper, Gaussian, spatially varying Gaussian, mixed noise,
  and strong axis-aligned periodic stripes.
- Uses a conservative spectral-peak check to route periodic stripes through a
  Fourier notch filter; other inputs keep the existing denoising path.
- Uses NumPy and SciPy; no trained model, pretrained weights, or BM3D.

## How it works

```mermaid
flowchart TD
    A["Input grayscale image"] --> B["Detect extreme impulse candidates"]
    B --> C["Replace candidates with 3x3 local median"]
    C --> D{"Strong periodic stripe peak?"}
    D -->|Yes| E["Suppress symmetric peaks with a 2D Fourier notch"]
    D -->|No| F["Keep repaired image"]
    E --> G["Estimate residual noise sigma and spatial profile"]
    F --> G
    G --> H{"Estimated sigma < 8?"}
    H -->|Yes| I{"Fourier notch applied?"}
    I -->|Yes| P["Return Fourier-filtered image"]
    I -->|No| Q["Apply light Gaussian smoothing"]
    H -->|No| J{"Spatial trend detected?"}
    J -->|Yes| K["Build per-pixel sigma map"]
    J -->|No| L["Use constant sigma map"]
    K --> M["Detail-adaptive Gaussian estimate"]
    L --> M
    K --> N["Local 5x5 Wiener estimate"]
    L --> N
    M --> O["Blend estimates"]
    N --> O
    P --> R["Clip, round, and save grayscale PNG"]
    Q --> R
    O --> R
```

The impulse detector only repairs near-black or near-white pixels when they
also differ substantially from their local median. Fourier processing is
limited to strong periodic stripes detected in the image's row/column
projections. For other noise, the denoiser uses its existing adaptive
Gaussian/Wiener path. If Fourier filtering leaves little residual noise, the
filtered image is returned without additional smoothing.

See [roadmap.md](./roadmap.md) for the estimation details, design constraints,
limitations, and development notes.

## Interactive method comparison

The English notebook `denoising_methods_comparison.ipynb` explains and compares
the mean, median, Gaussian, adaptive, and Fourier-notch methods on Development
examples and a reproducible synthetic periodic-stripe example. It also
contains an editable one-factor parameter sweep for the Gaussian-radius
formula, scored on all 24 Development images. The selected production settings
are base `0.35`, slope `0.035`, onset `8.0`, minimum radius `0.35`, and maximum
radius `0.7`. Install the optional notebook dependencies with
`uv sync --locked --group notebook`, then open the notebook in VS Code or
Jupyter and run all cells.

## Data

- `development/clean/`: 24 clean grayscale reference crops.
- `development/noisy/`: the corresponding development inputs, `D001.png` to
  `D024.png`.
- `development/development_manifest.csv`: clean/noisy mapping, noise family,
  parameters, and seed for each development input.
- `development/noisy_test/noisy/`: 24 reproducibly generated test inputs.
- `development/noisy_test/test_manifest.csv`: metadata for the generated test
  set.

The generated set has six samples from each noise family. It reuses the clean
development crops, so treat it as a local stress test—not as an independent
holdout or a substitute for the instructor's hidden evaluation set.

Regenerate the test images and manifest from the project root:

```bash
uv run python development/noisy_test/generate_noisy_test.py
```

## Quick start

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).

Create the project environment and install the locked dependencies:

```bash
uv sync --locked
```

Run the denoiser on the development inputs:

```bash
uv run python main.py --input-dir development/noisy --output-dir development_outputs
```

Run it on the generated test inputs:

```bash
uv run python main.py --input-dir development/noisy_test/noisy --output-dir noisy_test_outputs
```

The CLI accepts arbitrary input and output directories. It writes one grayscale
8-bit PNG per input. The implementation supports both 128x128 and 256x256
images.

## Evaluate

`tools/metrics.py` calculates PSNR for one reference/output pair:

```bash
uv run python tools/metrics.py development/clean/aerial_256_q1.png development_outputs/D001.png
uv run python tools/metrics.py development/clean/aerial_256_q1.png noisy_test_outputs/T001.png
```

The metric uses peak value 255 and floating-point mean squared error over the
whole image. The assignment's primary score is the equal-weight mean of the
four family mean PSNRs.

Current measurements for `BlindAdaptiveDenoiser`:

- Development set, 24 images: Gaussian **29.58 dB**, salt-and-pepper
  **36.64 dB**, mixed **30.59 dB**, spatial Gaussian **29.33 dB**; equal-weight
  family mean **31.54 dB**.
- Generated `noisy_test` set, 24 images: Gaussian **30.03 dB**,
  salt-and-pepper **36.70 dB**, mixed **30.81 dB**, spatial Gaussian
  **29.29 dB**; equal-weight family mean **31.71 dB**.

These are local measurements, not a prediction of hidden-test performance.
The generated test set shares its clean sources with Development.

## Development checks

Ruff is included in the development dependency group:

```bash
uv run ruff check .
uv run ruff format --check .
```

To apply Ruff's automatic fixes and formatting:

```bash
uv run ruff check --fix .
uv run ruff format .
```

## Project layout

```text
.
├── denoiser.py                 # Adaptive denoising algorithm
├── main.py                     # CLI and stable denoise_image entry point
├── requirements.txt            # pip-compatible runtime dependencies
├── tools/
│   └── metrics.py              # PSNR evaluation helper
├── development/
│   ├── clean/
│   ├── noisy/
│   ├── development_manifest.csv
│   └── noisy_test/
│       ├── noisy/
│       ├── generate_noisy_test.py
│       └── test_manifest.csv
├── pyproject.toml              # Project dependencies and Ruff config
└── uv.lock                     # Resolved dependency versions
```

`PREVIEW_EXTENSION_DEVELOPMENT.png` is a visual overview, not evaluation input.
