# Security Policy: Holoscan Multimedia

## Reporting a Vulnerability

If you discover a potential security vulnerability, **do not open a public issue,
merge request, or discussion**.

Use one of these private reporting channels:

- **Web (preferred):**
  [NVIDIA Vulnerability Disclosure Program](https://www.nvidia.com/en-us/security/)
- **Email:** [psirt@nvidia.com](mailto:psirt@nvidia.com). Encrypt sensitive reports with the
  [NVIDIA public PGP key](https://www.nvidia.com/en-us/security/pgp-key).
- **GitLab:** Use this project's **Security** area and private vulnerability reporting workflow
  when it is enabled. If that workflow is unavailable, use the NVIDIA web portal or email.

Include:

- Holoscan Multimedia version, commit, or affected branch
- Holoscan SDK, CUDA, NVIDIA driver, GPU, architecture, and operating-system versions
- Vulnerability type and potential impact
- Step-by-step reproduction instructions
- A minimal H.264 or HEVC stream, packet sequence, or proof of concept when available
- Relevant diagnostics, excluding credentials, private media, and other sensitive data

NVIDIA's Product Security Incident Response Team (PSIRT) will acknowledge the report, validate
and assess it, coordinate a fix, and publish a security bulletin when appropriate.

## Supported Versions

Holoscan Multimedia is in early development. Security fixes are applied to the current development
branch. A version declaration or source tag alone does not establish a supported
binary channel or additional platform qualification. Reproduce reports against the newest
available revision when possible and identify any older affected revision.

## Security Architecture and Context

Holoscan Multimedia is a native C++ Holoscan library. `VideoDecoderOp` accepts contiguous,
host-resident H.264 or HEVC bitstream packets through a Holoscan input port, submits them to the
NVIDIA Video Codec SDK's NVDEC parser and decoder, and emits NV12 or P010 frames in CUDA device
memory. It does not provide a network listener, demultiplexer, authentication service, persistent
data store, encryption layer, or authorization policy.

The main security boundaries are:

- **Compressed input boundary:** Packet bytes originate in another operator and may ultimately
  come from a file, capture device, or network source. They are untrusted until the surrounding
  application establishes provenance and policy.
- **Driver boundary:** `nvdec_backend.cpp` passes compressed syntax and decode parameters to
  NVIDIA driver entry points loaded from `libnvcuvid.so.1`. CUDA driver and runtime APIs manage
  contexts, allocations, and device copies.
- **GPU-memory boundary:** Decoded surfaces remain in device memory. The operator copies each
  surface into a Holoscan-managed tensor pool on the activation stream and rejects output placed
  on a different CUDA device.
- **Application boundary:** The embedding Holoscan application chooses packet sources, declared
  maximum dimensions, CUDA placement, queue policy, downstream consumers, and process privileges.
- **Build boundary:** CMake can obtain `nv-codec-headers` from the host or fetch the configured
  upstream tag. Release builders are responsible for trusted dependency sources and artifact
  provenance.

The example application reads a local Annex-B elementary stream into host memory and is intended
for demonstration and validation, not as a hardened media-ingestion service.

### Threat Model

1. **Malformed compressed-stream input:** A crafted H.264 or HEVC packet sequence reaches
   `cuvidParseVideoData`, parser callbacks, and decoder entry points. A defect in this module or
   the installed driver could cause a crash, incorrect memory access, or GPU failure. Applications
   that accept media from untrusted sources must treat decoding as a hostile-input boundary and
   keep drivers updated.

2. **Host or GPU resource exhaustion:** The example source reads its entire input file into
   memory. A stream may also request large dimensions or many decode surfaces before the operator
   can reject output exceeding `max_width` and `max_height`. Large files, sustained packet rates,
   or repeated session failures can consume host memory, GPU memory, scheduler capacity, or decode
   engine time.

3. **Dynamic-library substitution:** The ffnvcodec loader resolves `libcuda.so.1`,
   `libnvcuvid.so.1`, and potentially `libnvidia-encode.so.1` through the operating-system dynamic
   loader. An attacker who controls the process environment, library search configuration, or
   filesystem locations could substitute a malicious library before decoding begins.

4. **CUDA context or device-placement confusion:** The backend retains the selected device's
   primary context and operations may execute on different scheduler threads. Incorrect context
   restoration, stale device state, or cross-device tensor placement could corrupt output,
   disclose data to an unintended consumer in the same process, or terminate the pipeline.

5. **Asynchronous surface lifetime errors:** NVDEC-owned mapped surfaces, backend frame buffers,
   Holoscan tensor loans, and CUDA streams have different lifetimes. Missing synchronization or
   reuse before a copy completes could produce torn frames or expose stale GPU-memory contents.

6. **Dependency-source compromise:** A clean host may fetch `nv-codec-headers` and GoogleTest from
   configured Git repositories, while Python package builders resolve a lower-bounded
   `scikit-build-core`. A compromised upstream, mutable tag, package index, or build environment
   could inject code into builds or tests.

### Critical Security Assumptions

- The host operating system, dynamic loader configuration, NVIDIA driver, GPU firmware, CUDA
  runtime, and Holoscan SDK are trusted, supported, and patched.
- The embedding application authenticates or otherwise establishes trust in media sources. This
  module does not authenticate packets, enforce media authorization, or provide transport
  security.
- Callers set realistic non-zero maximum dimensions, bound packet size and rate, and apply
  process-level resource controls appropriate for untrusted media.
- Input tensors satisfy the declared contiguous host-memory contract for their entire processing
  lifetime.
- The Holoscan runtime preserves tensor-pool isolation and places decoder output on the same CUDA
  device as the activation stream.
- Downstream operators are authorized to access decoded device memory and correctly honor image
  encoding, plane layout, color-space, and significant-bit metadata.
- Production builds use reviewed dependency versions, trusted mirrors or package repositories,
  and verified release artifacts. The development container is not itself a security boundary.
- The example file reader is used only with files whose size is constrained by the caller or the
  deployment environment.
