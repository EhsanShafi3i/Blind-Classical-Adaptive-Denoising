# Blind Classical Image Denoising

An automatic grayscale image denoiser built from classical filters. It detects
impulse noise, estimates Gaussian noise from the input image, and adapts its
filtering to local image detail and spatial noise variation.

## Features

- Processes each image independently; no filename-based decisions or network
  access at inference time.
- Supports 8-bit grayscale PNG input and preserves each image's dimensions and
  filename.
- Handles salt-and-pepper, Gaussian, spatially varying Gaussian, and mixed
  noise.
- Uses NumPy and SciPy; no trained model, pretrained weights, or BM3D.

## How it works

```mermaid
flowchart TD
    A["Input grayscale image"] --> B["Detect extreme impulse candidates"]
    B --> C["Replace candidates with 3x3 local median"]
    C --> D["Estimate noise sigma and spatial profile"]
    D --> E{"Estimated sigma < 8?"}
    E -->|Yes| F["Apply light Gaussian smoothing"]
    E -->|No| G{"Spatial trend detected?"}
    G -->|Yes| H["Build per-pixel sigma map"]
    G -->|No| I["Use constant sigma map"]
    H --> J["Detail-adaptive Gaussian estimate"]
    I --> J
    H --> K["Local 5x5 Wiener estimate"]
    I --> K
    J --> L["Blend estimates"]
    K --> L
    F --> M["Clip, round, and save grayscale PNG"]
    L --> M
```

The impulse detector only repairs near-black or near-white pixels when they
also differ substantially from their local median. For stronger noise, the
denoiser combines detail-adaptive Gaussian filtering with a local Wiener
estimate. The Wiener estimate contributes 40% for constant noise and 25% when
a spatial noise trend is detected. Lower-noise inputs use a conservative
Gaussian filter without the Wiener blend.

See [roadmap.md](./roadmap.md) for the estimation details, design constraints,
limitations, and development notes.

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

- Development set, 24 images: Gaussian **29.56 dB**, salt-and-pepper
  **36.64 dB**, mixed **30.59 dB**, spatial Gaussian **29.17 dB**; equal-weight
  family mean **31.49 dB**.
- Generated `noisy_test` set, 24 images: Gaussian **29.85 dB**,
  salt-and-pepper **36.70 dB**, mixed **30.82 dB**, spatial Gaussian
  **29.26 dB**; equal-weight family mean **31.66 dB**.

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
