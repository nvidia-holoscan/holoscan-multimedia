# Developer Guide — Holoscan Multimedia

This guide covers the layout, build system, and day-to-day workflow for developing and
distributing this Holoscan Module.

---

## Module layout

```text
holoscan-multimedia/
├── holoscan_multimedia             # CLI wrapper (delegates to holoscan-cli)
├── Dockerfile                      # Development container image
├── CMakeLists.txt                  # Root CMake — orchestrates operators/applications/tests
├── pyproject.toml                  # Python packaging metadata (scikit-build-core)
├── metadata.json                   # Module-level metadata (schema: urn:holohub:module:v2)
├── cmake/                          # Build helpers + the codec header dependency
├── tools/                          # Public metadata, copyright and documentation checks
├── docs/                           # Public SDK baseline, image target and guide manifest
├── operators/
│   ├── video_encoder_op/           # Same layout as video_decoder_op/
│   └── video_decoder_op/
│       ├── video_decoder_op.cpp / .hpp  # Operator implementation
│       ├── detail/                 # Private codec backend interface + NVDEC backend
│       ├── tests/                  # GTest suite for this operator, with its test data
│       ├── README.md               # Operator-level documentation
│       └── metadata.json           # Operator-level metadata
├── applications/
│   ├── h264_decode_example/cpp/    # Annex-B packet source and decode/report graph
│   └── h264_encode_example/cpp/    # Decode/encode graph and Annex-B file sink
├── python/holoscan_multimedia/
│   └── __init__.py                 # Canonical provider; SDK discovers the `holoscan.multimedia` alias
└── tests/
    └── python/                     # pytest suite (module-wide)
```

---

## `holoscan_multimedia` wrapper commands

The `holoscan_multimedia` script at the module root wraps the `holoscan-cli` package with module-specific
defaults. On a host, its first run creates a managed virtual environment and installs
`holoscan-cli` there (internet required); subsequent runs reuse that environment. Containers
reuse the package installed into the image during the Docker build.

| Command | What it does |
| --- | --- |
| `./holoscan_multimedia run-container` | Build and start the development container |
| `./holoscan_multimedia build h264_decode_example --language cpp` | Build the C++ decode example inside the container |
| `./holoscan_multimedia run h264_decode_example` | Run the decode example pipeline |
| `./holoscan_multimedia build h264_encode_example --language cpp` | Build the transcode example |
| `./holoscan_multimedia test` | Run CTest (C++ unit tests) and pytest |

The [decode guide](applications/h264_decode_example/README.md) documents the sample input
and how to run the decoder. The [transcode guide](applications/h264_encode_example/README.md)
documents its input, container and local-build commands, and the two codec round-trip tests. Enabling both
`APP_h264_encode_example` and `APP_h264_decode_example` registers both round-trip steps.

The wrapper file owns the holoscan-cli version: bump
`HOLOSCAN_CLI_PINNED_VERSION` in `./holoscan_multimedia` to upgrade the CLI everywhere;
the Dockerfile copies and runs the wrapper, so the image follows the same
pin. Set `HOLOSCAN_CLI_INSTALL_ARGS` to override the pip index arguments, or
`HOLOSCAN_CLI_SOURCE` to a local checkout for host-side CLI development.

Holoscan CLI 5 requires Python 3.11 or newer. For a fresh managed environment on a host
with an older `python3`, the wrapper uses uv to create a Python 3.12 venv, downloading
Python if needed. This is a temporary workaround for environments such as Ubuntu 22.04;
Ubuntu 22.04 hosts are not a long-term support target.

**Known issue: existing managed venvs with Python below 3.11.** The wrapper checks that
an existing managed venv has pip, but does not check its Python version before reusing
it. A venv created with Python 3.10 can therefore bypass the Python 3.12 bootstrap and
fail to install Holoscan CLI 5. The wrapper does not automatically migrate that venv.
To work around this, select a previously unused directory, for example:

```bash
export HOLOSCAN_CLI_VENV="$HOME/.local/share/holoscan-cli/venv-py312"
./holoscan_multimedia version
```

Keep this override set for subsequent commands so they reuse the new environment.

---

## Building without the wrapper

With the [SDK prerequisites](README.md#sdk-setup) available locally, build just
the C++ decode example from the repository root:

```bash
cmake -S . -B build/decode-example \
  -DAPP_h264_decode_example=ON -DHOLOSCAN_MULTIMEDIA_BUILD_TESTING=OFF
cmake --build build/decode-example --target h264_decode_example --parallel
```

Enabling the example also enables its `video_decoder_op` dependency.

To build all C++ operators, applications and tests, use the following commands. Python
bindings remain opt-in and have separate build requirements.

```bash
cmake -S . -B build -DHOLOSCAN_MULTIMEDIA_BUILD_ALL=ON \
  -DHOLOSCAN_MULTIMEDIA_BUILD_TESTING=ON
cmake --build build -j"$(nproc)"
```

Run C++ tests:

```bash
ctest --test-dir build --output-on-failure -L unit
```

---

## Naming conventions

| Context | Convention | Example |
| --- | --- | --- |
| Python import / C++ namespace | `snake_case` | `holoscan.multimedia` |
| Repository folder | `holoscan-<slug>` (kebab) | `holoscan-multimedia` |
| Debian package | `holoscan-<slug>` (kebab) | `holoscan-multimedia` |
| PyPI package | `holoscan-<slug>-cu13` | `holoscan-multimedia-cu13` |
| CMake option prefix | `UPPER_SNAKE` | `HOLOSCAN_MULTIMEDIA_BUILD_TESTING` |

---

## Build and package boundary declaration

This is the authoritative statement of what this module builds, exports, and depends on.

| Aspect | Declaration |
| --- | --- |
| Build option | `HOLOSCAN_MULTIMEDIA_BUILD_ALL` (default OFF); per-subproject `OP_<name>`, `APP_<name>`, `PKG_<name>` |
| Python option | `HOLOSCAN_MULTIMEDIA_BUILD_PYTHON`; defaults from CLI `HOLOHUB_BUILD_PYTHON`, then SDK `HOLOSCAN_BUILD_PYTHON`, otherwise OFF; wheels always enable the provider |
| Test option | `HOLOSCAN_MULTIMEDIA_BUILD_TESTING` (default ON standalone, OFF when nested) |
| Supported build contexts | Standalone top-level CMake project; nested via `add_subdirectory` from a parent HoloHub-style build |
| Public target aliases | `holoscan::video_decoder_op`, `holoscan::video_encoder_op` |
| Public include root | `operators/` at build time, `include/` at install time |
| C++ namespace | `holoscan::multimedia` |
| Python package | `holoscan_multimedia`, discovered as `holoscan.multimedia` |
| Package / install component | Debian `holoscan-multimedia`; PyPI `holoscan-multimedia-cu13`, wheel component `holoscan-wheel-multimedia` |
| Consumer `find_package` form | `find_package(holoscan-multimedia)`, export set `holoscan_multimedia_targets` |
| SDK dependency | `find_package(holoscan 5.1 REQUIRED COMPONENTS core sensor_io)`; building the C++ tests also needs the `testing` component |
| External dependencies | NVIDIA Video Codec SDK (build-time headers, driver-provided runtime); CUDA Toolkit |
| Supported platforms | x86_64 + dGPU and SBSA aarch64 + dGPU have CI lanes; SBSA requests zero GPUs. Individual codec-test results establish decode/encode coverage; SDK 5.1 qualification requires exact-source hosted results; Jetson Thor (incl. AGX iGPU) and IGX Thor + dGPU are targets on the same Video Codec SDK backend with no runner yet. Orin is out of scope for this module. See the matrix in [README.md](README.md). |
| Test labels | `unit` (no GPU), `codec` (needs a decode engine; registration gated by `HOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS`), `python` |
| Operator-level codec tests | `operators/video_decoder_op/tests/test_video_decoder_op_functional.cpp`, run through `holoscan::testing`. A missing engine skips them; set `MULTIMEDIA_REQUIRE_CODEC_TESTS=1` on a runner known to have one to fail instead. The two-device tests need a second GPU and skip otherwise. |
| Install component | C++: `holoscan-multimedia`; Python provider and metadata: `holoscan-multimedia-python_libs` |

### Dependency ownership

Nothing codec-related is vendored into this repository or redistributed in the module's binary
artifacts.

The NVDEC/NVENC declarations come from [ffnvcodec](https://github.com/FFmpeg/nv-codec-headers)
(MIT notice), resolved by `cmake/VideoCodecDependency.cmake` — from the system `pkg-config`
module when present, otherwise fetched at the pinned tag. The headers are header-only:
`dynlink_loader.h` resolves `libnvcuvid` and `libnvidia-encode` at run time via `dlopen`, so
there is no link-time driver dependency and nothing driver-owned ships in the Debian packages
or wheels.

The ffnvcodec tag pins the minimum driver version. Keep these three in sync when bumping it:

| Location | Setting |
| --- | --- |
| `cmake/VideoCodecDependency.cmake` | `FFNVCODEC_VERSION` |
| `Dockerfile` | `ARG FFNVCODEC_VERSION` |
| `README.md` | driver floor in the Requirements table |

See [Dependency isolation](README.md#dependency-isolation) for the full rationale.

---

## Codec backend architecture

Operators do not call the Video Codec SDK directly. A narrow internal backend interface sits
between them:

```text
VideoDecoderOp / VideoEncoderOp     <- Holoscan 5.x Operator<>, ImageT ports
        |
        v
  codec backend interface            <- internal, not installed as public API
        |
        +-- Video Codec SDK backend  <- NVDEC / NVENC; x86, SBSA, Jetson Thor, IGX Thor
        |
        +-- (no second backend; see below)
```

**There is one backend today and none planned for 5.x.** Thor is the supported Jetson platform
and reaches NVENC/NVDEC through the Video Codec SDK, the same API as x86 and SBSA, so a single
implementation covers every supported platform. Orin would need an L4T/V4L2 backend and is out
of scope for this release.

The interface therefore earns its place as an API boundary rather than as platform dispatch: it
keeps the ffnvcodec and CUDA driver headers out of the operators' public headers, which forward
declare the backend and hold it behind a pointer. That isolation is worth having with one
implementation. If a second platform is ever taken on, the seam is already where it needs to be
— but it is not being carried on that expectation.

Two rules keep this useful rather than ceremonial:

- The interface speaks in **device-resident surfaces plus format metadata**, not in converted
  RGBA frames. That is what lets the operators stamp `encoding`, `color_space`, and
  `plane_layouts` onto `ImageT` without an extra pass over the pixels.
- Backend headers stay under the private source tree and are never installed. Adding a backend
  must not change the operators' public API.

See [Using the Video Codec SDK](README.md#using-the-video-codec-sdk)
for the backend rationale and platform scope.

### Operator contract

Operators target the Holoscan 5.x contract: `Operator<>`, typed `Input`/`Output` ports,
`expected<>` error handling, and the staged `setup` / `start` / `compute` / `stop` lifecycle.
Codec session setup belongs in `start`, teardown in `stop` — not in `compute`.

---

## Test placement

C++ tests live beside the operator they cover (`operators/<op>/tests/`), not in a shared
top-level directory, so an operator added later brings its own coverage without editing a file
shared with every other operator. They are gated in the operator's own `CMakeLists.txt` so a
build that only wants the library does not need `find_package(GTest)`.

`enable_testing()` therefore has to run **before** the operator subdirectories are processed.
`gtest_discover_tests()` registers nothing if CTest has not been enabled by the time it runs,
and it does so silently — a green build with an empty suite.

Only the module-wide pytest suite is registered from `tests/CMakeLists.txt`.

---

## Further reading

- [HoloHub documentation](https://github.com/nvidia-holoscan/holohub)
- [Holoscan SDK documentation](https://docs.nvidia.com/holoscan/sdk-user-guide/introduction/getting-started)
- [Holoscan Module ecosystem](https://nvidia-holoscan.github.io/)

## Documentation sources and SDK baseline

Maintain the root and component READMEs beside their source. See
[docs/README.md](docs/README.md) for the SDK guide navigation manifest and local
checks. Generated MDX is build output, not maintained module source.

<!-- module-docs:sdk-source -->
This release targets Holoscan SDK 5.1.0. Public source tag `v5.1.0` is
planned; this record does not mean it has been published.
<!-- /module-docs:sdk-source -->

<!-- module-docs:sdk-core -->
The module metadata requires Holoscan SDK >= 5.1.0.
This requirement does not establish package availability or platform qualification.
<!-- /module-docs:sdk-core -->

<!-- module-docs:sdk-public-image -->
Planned public GA image (not an available development input):

```text
nvcr.io/nvidia/clara-holoscan/holoscan:v5.1.0-cuda13
```
<!-- /module-docs:sdk-public-image -->
