#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check or update marked SDK references from Multimedia's maintained build inputs.

Public source availability and the Camera-style planned image record live in docs/. Internal
development inputs remain separate from those planned public destinations.
This checker makes no service availability or qualification claim.
"""

import argparse
import json
import re
from pathlib import Path

DOCUMENTS = {
    "README.md": {"sdk-source", "sdk-core", "sdk-public-image"},
    "DEVELOPER.md": {"sdk-source", "sdk-core", "sdk-public-image"},
}
START = re.compile(r"^<!-- module-docs:([a-z-]+) -->$")
END = re.compile(r"^<!-- /module-docs:([a-z-]+) -->$")
TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)(?:-(ea\d+|rc\d+))?(?:\.post\d+)?")


def public_input(root, path, key):
    data = json.loads((root / path).read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {key, "availability"}
        or not isinstance(data[key], str)
        or not data[key].strip()
        or data["availability"] not in {"planned", "published"}
    ):
        raise ValueError(f"{path} requires {key} and explicit planned/published availability")
    return data[key], data["availability"]


def render(root, key):
    if key == "sdk-source":
        tag, availability = public_input(root, "docs/sdk-baseline.json", "sdk_source_tag")
        match = TAG.fullmatch(tag)
        if not match:
            raise ValueError("SDK source tag must be vX.Y.Z[-eaN|-rcN][.postN]")
        label = f"{match[1]}.{match[2]}.{match[3]}"
        if match[4]:
            label += " " + match[4].upper()
        if availability == "planned":
            return (
                f"This release targets Holoscan SDK {label}. Public source tag `{tag}` is\n"
                "planned; this record does not mean it has been published.\n"
            )
        return (
            f"The published SDK {label} source tag (`{tag}`) is one baseline; see the\n"
            f"[SDK {label} release notes](https://github.com/nvidia-holoscan/holoscan-sdk/blob/{tag}/RELEASE_NOTES.md)\n"
            "for release details.\n"
        )
    if key == "sdk-core":
        metadata = json.loads((root / "metadata.json").read_text())
        minimum = metadata["module"]["holoscan_sdk"]["minimum_required_version"]
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", minimum):
            raise ValueError("invalid minimum SDK version")
        return (
            f"The module metadata requires Holoscan SDK >= {minimum}.\n"
            "This requirement does not establish package availability or platform qualification.\n"
        )
    if key == "sdk-public-image":
        data = json.loads((root / "docs/ga-container.json").read_text())
        if not isinstance(data, dict) or set(data) != {"planned_sdk_image"}:
            raise ValueError("docs/ga-container.json requires only planned_sdk_image")
        image = data["planned_sdk_image"]
        if not isinstance(image, str):
            raise ValueError("planned_sdk_image must be a string")
        if not re.fullmatch(
            r"nvcr\.io/nvidia/clara-holoscan/holoscan:v[0-9]+\.[0-9]+\.[0-9]+-cuda13"
            r"(?:@sha256:[0-9a-f]{64})?",
            image,
        ):
            raise ValueError("expected a public SDK CUDA 13 image target")
        return f"Planned public GA image (not an available development input):\n\n```text\n{image}\n```\n"
    if key == "sdk-default-image":
        matches = re.findall(
            r'^export HOLOSCAN_CLI_BASE_IMAGE="\$\{HOLOSCAN_CLI_BASE_IMAGE:-([^}\n]+)\}"$',
            (root / "holoscan_multimedia").read_text(),
            re.MULTILINE,
        )
        if len(matches) != 1:
            raise ValueError("expected one literal wrapper SDK image default")
        return f"The wrapper's default remains\n`{matches[0]}`.\n"
    raise ValueError(f"unknown documentation key: {key}")


def rewrite(root, text, required=None):
    output = []
    active = None
    seen = set()
    for line in text.splitlines(keepends=True):
        begin = START.fullmatch(line.rstrip("\r\n"))
        end = END.fullmatch(line.rstrip("\r\n"))
        if begin:
            if active:
                raise ValueError("nested documentation marker")
            active = begin[1]
            if active in seen:
                raise ValueError("duplicate documentation marker")
            seen.add(active)
            output.extend((line, render(root, active)))
        elif end:
            if active != end[1]:
                raise ValueError("unmatched documentation end marker")
            output.append(line)
            active = None
        elif "module-docs:" in line:
            raise ValueError("malformed documentation marker")
        elif active is None:
            output.append(line)
    if active:
        raise ValueError("unclosed documentation marker")
    if required is not None and seen != required:
        raise ValueError(f"expected documentation markers {sorted(required)}, found {sorted(seen)}")
    return "".join(output)


def synchronize(root, write=False):
    changes = {}
    # Validate every document before writing any, so a malformed later file
    # cannot leave an incomplete version update.
    documents = dict(DOCUMENTS)
    for name, required in documents.items():
        path = root / name
        if not path.exists():
            raise ValueError(f"missing required document: {name}")
        original = path.read_text()
        updated = rewrite(root, original, required)
        if updated != original:
            changes[name] = updated
    if write:
        for name, updated in changes.items():
            (root / name).write_text(updated)
    return list(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    try:
        changed = synchronize(Path(__file__).resolve().parents[1], args.write)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    if changed:
        print(("Updated: " if args.write else "Documentation drift: ") + ", ".join(changed))
        if args.check:
            print("Run python3 tools/sync_doc_versions.py --write and review the diff.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
