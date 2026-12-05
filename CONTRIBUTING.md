<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to Holoscan Multimedia

Thanks for your interest in contributing. This module extends the
[Holoscan SDK](https://developer.nvidia.com/holoscan-sdk) with hardware-accelerated video
components.

## Before you start

- Read [DEVELOPER.md](DEVELOPER.md) for the module layout, build system, and the build and
  package boundary declaration.
- Read [README.md](README.md) for the codec backend rationale and the platform support matrix.

## Development workflow

1. Fork the repository and develop on a branch.
2. Build and test locally:

   ```bash
   ./holoscan_multimedia run-container
   # inside the container
   ./holoscan_multimedia build h264_decode_example
   ./holoscan_multimedia test
   ```

3. Run the formatters and linters before committing:

   ```bash
   pre-commit run --all-files
   ```

4. Open a merge request against `main`.

Rebase onto the tip of `main` before pushing:

```bash
git fetch origin && git rebase origin/main
```

## Commit messages

Follow the [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)
specification:

```text
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Common types: `feat`, `fix`, `docs`, `test`, `build`, `ci`, `refactor`, `perf`, `chore`.

Scope the change to the component it touches, for example
`feat(decoder): emit NV12 frames with color space stamped`.

## Code style

- **C++**: C++20, formatted with `clang-format` using the repository `.clang-format`.
  Public headers carry Doxygen comments.
- **Python**: formatted and linted with `ruff` using the configuration in `pyproject.toml`.
- Every source file carries an SPDX copyright and license header.

## Operator conventions

- Image-typed ports carry `holoscan::schema::ImageT`, not a bare `Tensor`. Stamp
  `encoding`, `color_space`, and `plane_layouts` on every image a component produces.
- Keep decoded and encoded surfaces device-resident wherever the hardware allows it. Do not
  add a host round-trip for a format conversion a downstream consumer may not need.
- Codec backend work goes behind the internal backend interface rather than into operator
  bodies, so that a platform backend can be added without reshaping the operators.

## Tests

- Unit tests are labelled `unit` and must run without a GPU.
- Tests that need a hardware codec engine are labelled separately, so CPU-only runners can
  still exercise the build and the host-side logic.
- New operators need at least construction, port, and parameter coverage in both C++ and
  Python.

## Licensing

Contributions are accepted under [Apache-2.0](LICENSE).

The NVDEC/NVENC API headers come from [ffnvcodec](https://github.com/FFmpeg/nv-codec-headers)
under an MIT notice, resolved at configure time by `cmake/VideoCodecDependency.cmake`. Do not
vendor codec headers or driver libraries into this repository, and do not add a link-time
dependency on a driver library — the codec runtime is resolved via `dlopen` from the installed
driver. See [Dependency isolation](README.md#dependency-isolation).

## Reporting issues

Open an issue describing the platform (architecture, GPU, driver, CUDA, Holoscan SDK version),
the codec and container format involved, and a minimal reproduction.

### Signing Off Your Work

- We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  - Any contribution which contains commits that are not Signed-Off will not be accepted.

- To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```text
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO (<https://developercertificate.org/>):

  ```text
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this
    license document, but changing it is not allowed.


    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I
        have the right to submit it under the open source license
        indicated in the file; or

    (b) The contribution is based upon previous work that, to the best
        of my knowledge, is covered under an appropriate open source
        license and I have the right under that license to submit that
        work with modifications, whether created in whole or in part
        by me, under the same open source license (unless I am
        permitted to submit under a different license), as indicated
        in the file; or

    (c) The contribution was provided directly to me by some other
        person who certified (a), (b) or (c) and I have not modified
        it.

    (d) I understand and agree that this project and the contribution
        are public and that a record of the contribution (including all
        personal information I submit with it, including my sign-off) is
        maintained indefinitely and may be redistributed consistent with
        this project or the open source license(s) involved.
  ```

Link to DCO: <https://developercertificate.org/>
