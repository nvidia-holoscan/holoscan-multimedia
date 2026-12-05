# Holoscan Multimedia

Hardware-accelerated video codec components for Holoscan SDK 5.1 pipelines.

This is a Holoscan Module: a self-contained, redistributable C++ library that
extends [Holoscan SDK](https://developer.nvidia.com/holoscan-sdk) with reusable
operators under the `holoscan::multimedia` namespace.

Choose the operator that matches your pipeline, then use the reference
applications to exercise decoding or transcoding on your host.

## Operators

| Operator | Purpose | Documentation |
| --- | --- | --- |
| `VideoDecoderOp` | Decode H.264/HEVC packets into device-resident frames | [Usage, ports and frame layout](operators/video_decoder_op/README.md) |
| `VideoEncoderOp` | Encode device-resident NV12 frames into H.264/HEVC packets | [Usage, configuration and limitations](operators/video_encoder_op/README.md) |

Construction, typed-port contracts and backend limitations are documented with
each operator. The decoder consumes packets; a separate source supplies elementary
streams or demuxed container data.

### Connecting decoder and encoder

The decoder declares NV12 and P010 output, while the encoder requires NV12 in CUDA
memory. For a known eight-bit stream, narrow the decoder output before connecting
it to an NV12-only consumer, or insert a format converter. See the
[port-contract guide](operators/video_decoder_op/README.md#port-contracts).

## Applications

| Application | Purpose | Guide |
| --- | --- | --- |
| `h264_decode_example` | Decode an Annex-B H.264 elementary stream and report frame geometry | [Build, run and input preparation](applications/h264_decode_example/README.md) |
| `h264_encode_example` | Decode an eight-bit H.264 stream, re-encode its NV12 frames, and write Annex-B output | [Build, run and round-trip tests](applications/h264_encode_example/README.md) |

## Supported platforms

| Platform | Hardware codec | Backend | Status |
| --- | --- | --- | --- |
| x86_64 + discrete GPU | NVENC / NVDEC | Video Codec SDK | CI lane requests 1 GPU; inspect individual codec results |
| SBSA (aarch64) + discrete GPU | NVENC / NVDEC | Video Codec SDK | Build/unit/package CI; lane requests 0 GPUs |
| Jetson Thor, including AGX integrated GPU | NVENC / NVDEC (JetPack 7.1+) | Video Codec SDK | Target — no CI runner yet |
| IGX Thor + discrete GPU | NVENC / NVDEC | Video Codec SDK | Target — no CI runner yet |
| Jetson Orin (any) | NVENC / NVDEC silicon present on AGX and NX | — | Out of scope for this module |
| IGX Orin | — | — | Out of scope for this module |

The Video Codec SDK path covers x86 dGPU, SBSA, Jetson Thor, and IGX Thor from a single
implementation. JetPack 7.1 exposes NVENC and NVDEC on Thor through the same APIs as a discrete
GPU, so those four platforms share one code path. The x86_64 and SBSA rows have CI lanes;
the SBSA lane requests zero GPUs. Inspect individual codec-test results and skips to establish
decode or encode coverage for the exact source and device. The lane verdict alone does not
establish that coverage. The Thor rows remain targets without automated runners.

> [!NOTE]
> **Orin is out of scope for this module.** This is a Multimedia scope statement, not a statement
> about what the Holoscan SDK runs on — consult the SDK's own platform documentation for that.
> Orin AGX and NX do carry codec silicon, but it is reached through the L4T Multimedia API (V4L2)
> rather than the Video Codec SDK, so supporting them would mean a second backend rather than a
> wider platform list — not something this release takes on. Orin Nano has no codec engine at all.
> Thor is the Jetson platform this module targets.

<!-- -->

> [!NOTE]
> Thor carries **one NVENC and one NVDEC engine**. Simultaneous-stream counts on Thor are bounded
> by that envelope; a use case needing more concurrent streams than one engine sustains needs to
> say so before it is designed around.

### Using the Video Codec SDK

- **Device-resident surfaces.** NVDEC returns frames in device memory, preserving
  the device-resident `ImageT` contract without a round trip through host memory.
- **Threading.** The NVDEC Programming Guide recommends driving
  `cuvidDecodePicture` and `cuvidMapVideoFrame` from separate threads because mapping
  blocks. The module can preserve that separation for streaming pipelines.
- **Backend scope.** The current x86_64 and SBSA discrete-GPU builds use this API.
  Jetson Thor also exposes the Video Codec SDK through JetPack 7.1 and newer;
  Thor remains a target pending validation as recorded in the platform matrix.
  This backend choice does not establish support for additional platforms.

## Build, test, and consume

### Quick Start

Complete [SDK setup](#sdk-setup) first, then run these commands from the repository root:

```bash
./holoscan_multimedia build h264_decode_example --language cpp
./holoscan_multimedia run h264_decode_example --language cpp \
  --run-args="operators/video_decoder_op/tests/data/test_640x480.h264"
./holoscan_multimedia test h264_decode_example --language cpp --no-xvfb \
  --ctest-options=-DHOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS=ON
./holoscan_multimedia package holoscan-multimedia --pkg-generator DEB
```

See the [application guide](applications/h264_decode_example/README.md) for
expected output, CLI options and conversion of container files to elementary streams.
For an encode workflow, follow the [transcode example](applications/h264_encode_example/README.md),
including its NV12 narrowing and NVENC/NVDEC requirements.
The [developer guide](DEVELOPER.md) covers wrapper prerequisites and build overrides.

## SDK setup

<!-- module-docs:sdk-core -->
The module metadata requires Holoscan SDK >= 5.1.0.
This requirement does not establish package availability or platform qualification.
<!-- /module-docs:sdk-core -->

### Requirements

| Requirement | Version |
| --- | --- |
| NVIDIA Driver | >= 580 |
| CUDA | >= 13.0 |
| Holoscan SDK | >= 5.1.0 (see note below) |

Two floors apply and the table states the stricter one. Holoscan SDK 5.1 requires CUDA 13 and an
R580 driver, so a host that satisfies the SDK satisfies this module. The codec path's own floor
is lower — R570, set by the ffnvcodec pin (`n13.0.19.1`, Video Codec SDK 13.0) — which matters
only if these operators are ever built against an older SDK.

<!-- module-docs:sdk-source -->
This release targets Holoscan SDK 5.1.0. Public source tag `v5.1.0` is
planned; this record does not mean it has been published.
<!-- /module-docs:sdk-source -->

<!-- module-docs:sdk-public-image -->
Planned public GA image (not an available development input):

```text
nvcr.io/nvidia/clara-holoscan/holoscan:v5.1.0-cuda13
```
<!-- /module-docs:sdk-public-image -->

The public image target is planned; use a separately selected available SDK image
with `HOLOSCAN_CLI_BASE_IMAGE` until publication.

The empty `tested_versions` arrays do not declare platform qualification.
CI build/test results and release hardware qualification are separate evidence;
a successful build does not establish support on every target platform.

The image's SDK lives under `/usr`. A sibling SDK checkout is not selected automatically.
To use a source-built SDK, explicitly select both its installation and development image:

```bash
export HOLOSCAN_SDK_INSTALL_DIR=/absolute/path/to/holoscan-sdk/public/install-x86_64
export HOLOSCAN_CLI_BASE_IMAGE=holoscan-sdk-build-x86_64:latest
./holoscan_multimedia build h264_decode_example
```

Use `aarch64` instead of `x86_64` for an ARM64 source build. Existing explicit
`HOLOSCAN_SDK_ROOT` and `--local-sdk-root` overrides remain available for source installations.

## Dependency isolation

The reason this module lives outside the Holoscan SDK repository is that its dependencies are
narrower in platform reach and different in license from the SDK core. The module is structured
so that neither of those properties leaks into the SDK or into what this module redistributes.

**Third-party code.** Nothing third-party is vendored into this repository. Three dependencies
are resolved at build time and none of them ships inside a redistributable artifact:
[ffnvcodec](https://github.com/FFmpeg/nv-codec-headers) (MIT, headers only — see below),
GoogleTest (BSD-3-Clause, test binaries only), and nanobind (BSD-3-Clause, Python bindings only). FFmpeg itself is neither linked nor distributed; the
`ffmpeg` command named in the example application's usage text is a suggestion for the reader to
convert their own input, not a dependency. The only binary file tracked here is the synthetic
H.264 test asset described in
[`operators/video_decoder_op/tests/data/README.md`](operators/video_decoder_op/tests/data/README.md).

**Codec API headers.** The NVDEC and NVENC declarations come from
[ffnvcodec](https://github.com/FFmpeg/nv-codec-headers) (`nv-codec-headers`), not from the
Video Codec SDK archive. That choice does two things:

- *License.* The ffnvcodec headers carry an MIT notice, so they can sit in a build that
  produces redistributable artifacts. The Video Codec SDK archive as a whole is governed by the
  [NVIDIA Software Developer License Agreement](https://developer.nvidia.com/designworks/sdk-samples-tools-software-license-agreement)
  — a different question, and one this module does not need to answer.
- *Linkage.* ffnvcodec ships `dynlink_loader.h`, which resolves `libnvcuvid` and
  `libnvidia-encode` at run time via `dlopen`. The module therefore has **no link-time
  dependency on a driver library**, and nothing driver-owned is redistributed in the Debian
  packages or Python wheels — the runtime comes from whatever driver is installed on the host.

The ffnvcodec tag pins the minimum driver version, so it is kept in sync in three places:
`FFNVCODEC_VERSION` in `cmake/VideoCodecDependency.cmake`, the `ARG` in the `Dockerfile`, and
the driver floor in the [Requirements](#requirements) table above.

**Rivermax** (future, for SMPTE ST 2110 components) is licensed separately and is not a
dependency of any component in this module today. When those components land, the same rule
applies: acquired externally, never vendored.

## Building from Source

| Requirement | Version |
| --- | --- |
| Holoscan SDK | >= 5.1.0 |
| CUDA Toolkit | 13.x, matching the Holoscan SDK CUDA pin |
| CMake | >= 4.0 (the Holoscan SDK minimum) |
| C++ compiler | C++20 (GCC 11+) |

See [building without the wrapper](DEVELOPER.md#building-without-the-wrapper)
for CMake commands and source-build configuration.

## Testing

```bash
./holoscan_multimedia test
```

Unit and hardware codec tests have separate labels. Some backend fixtures skip
when the required engine is unavailable. For the decoder operator-level functional
tests only, `MULTIMEDIA_REQUIRE_CODEC_TESTS=1` turns a missing decode engine into a
failure. That setting does not control the NVDEC backend fixtures, encoder tests,
or H.264 application tests. The H.264 examples require their expected frame counts
and can fail when decoding produces no frames.

Inspect individual results and skips when assessing codec coverage. See the
operator guides for test requirements and
[DEVELOPER.md](DEVELOPER.md#building-without-the-wrapper) for CTest commands and
build configuration. Test completion on one host does not establish qualification
on every target platform.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Developer-facing build, layout and
package-boundary details are in [DEVELOPER.md](DEVELOPER.md). Documentation
sources and local checks are described in [docs/README.md](docs/README.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).

The NVDEC/NVENC API headers come from
[ffnvcodec](https://github.com/FFmpeg/nv-codec-headers) under an MIT notice.
The installed NVIDIA driver supplies the codec runtime, which this module does
not redistribute. See [Dependency isolation](#dependency-isolation).
