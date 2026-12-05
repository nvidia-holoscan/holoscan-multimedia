<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Multimedia documentation

Maintain the module overview in the root `README.md` and the operator and
application guides in their own `README.md` files. These files remain useful
when browsing the source repository. Generated MDX belongs in an isolated SDK
documentation build tree; do not commit generated copies to this module.

## Maintained pages

`fern/index.yml` lists the source pages, explicit navigation titles and stable
slugs proposed for `modules/multimedia` in the Holoscan SDK guide:

| Source | Page slug |
| --- | --- |
| `README.md` | `overview` |
| `operators/video_decoder_op/README.md` | `video-decoder` |
| `operators/video_encoder_op/README.md` | `video-encoder` |
| `applications/h264_decode_example/README.md` | `h264-decode-example` |
| `applications/h264_encode_example/README.md` | `h264-encode-example` |

The manifest paths resolve relative to `docs/fern/index.yml`. Operator and
application groups use `skip-slug: true`, so their labels organize navigation
without adding another URL segment. Keep page slugs unique across the manifest.
Do not add empty pages for planned components.

Use inline relative Markdown links between maintained pages. The SDK importer
maps listed pages to their guide routes and copies relative image assets from
inside the checkout. Other existing source files remain source-browser links;
they are not imported automatically. Missing targets, paths outside the checkout,
invalid navigation and unbalanced `holoscan-module-internal` blocks fail import.
Fenced examples and inline code are preserved. External link reachability is a
separate check.

Documentation assembly and public-source projection are separate checks. Review
all mapped pages, assets and source-browser links before including them in an
externally accessible guide.

## SDK reference checks

The module targets SDK 5.1. `docs/sdk-baseline.json` records the planned public
source tag `v5.1.0`; `docs/ga-container.json` separately records the planned public
GA image using Camera's `planned_sdk_image` field. Source availability and the
planned-image field keep those inputs explicit, so this documentation does
not claim either destination already exists. Package metadata declares the 5.1
requirement without adding an unverified SDK 5.1 tested-version claim.

Keep the source and container records separate because they can advance
independently: an RC/EA source baseline can coexist with a planned GA image.
They are documentation inputs read by `tools/sync_doc_versions.py`, not build
or runtime configuration. The public wrapper owns its literal default; CMake,
Build requirements and internal CI own their actual dependency selections.
The record format matches Camera's SDK5.1 documentation update:

```json
{"sdk_source_tag": "v5.1.0", "availability": "planned"}
```

```json
{"planned_sdk_image": "nvcr.io/nvidia/clara-holoscan/holoscan:v5.1.0-cuda13"}
```

Inputs retain their separate owners:

| Input | Owner |
| --- | --- |
| Module version | Root `CMakeLists.txt`, `metadata.json` and `pyproject.toml` |
| Minimum SDK requirement | `metadata.json` |
| Wrapper image default (`module-docs:sdk-default-image`) | Literal default in `holoscan_multimedia` |
| Planned public source and image | `docs/sdk-baseline.json`, `docs/ga-container.json` |

Run the local check with Python 3.10 or newer:

```bash
python3 tools/sync_doc_versions.py --check
```

After intentionally changing an input, regenerate the marked references and
review the documentation diff:

```bash
python3 tools/sync_doc_versions.py --write
```

The pre-commit hook runs the check when its inputs change. Missing, duplicate,
malformed or unbalanced required markers fail. The helper validates all marked
documents before writing any; it does not access services, change build inputs,
prove that a package is available, or establish runtime/hardware qualification.

## SDK assembly integration

The SDK documentation builder registers Multimedia and accepts its maintained
manifest through the generic `--module-source NAME=PATH` option. From an SDK
public source checkout containing that integration, run:

```bash
python3 docs/scripts/build_holoscan_docs.py --skip-library-mdx \
  --module-source multimedia=/path/to/holoscan-multimedia
```

For a fetched source, the builder also accepts `--with-multimedia-docs` with
`--multimedia-repository` and `--multimedia-ref`. Select the repository and exact
source revision explicitly. Older SDK checkouts that register only Camera need
the Multimedia integration before accepting this manifest.

Pin both source commits for review and use an isolated documentation build tree.
Validate imported pages, links and Fern before claiming complete integration.
The module manifest supplies the encode example alongside the decode example;
adding another maintained page requires an entry in `docs/fern/index.yml`.
Publishing remains owned by the SDK documentation workflow; importing the
manifest does not publish documentation or configure previews.

The follow-up helper supports `module-docs:sdk-default-image` with Camera's
meaning: it renders the literal wrapper default independently of the planned
public image record. `module-docs:sdk-development-image` renders the configured rolling
internal development image, independently of the exact CI image pin. The internal development JSON has only sdk_development_image;
CI source provenance remains in internal/ci/holoscan-sdk.version.

The development image record is documentation-only, as in Camera. It selects
main-5x for the example environment override and is consumed only by this helper;
there is no separate internal/scripts/develop launcher. CI/release source and
image pins remain in internal/ci and do not follow this moving development tag.
