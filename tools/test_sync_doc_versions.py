#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise documentation drift and fail-closed marker handling without services."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import sync_doc_versions as sync


class DocumentationSyncTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = Path(__file__).resolve().parents[1]
        for name in (
            "README.md",
            "DEVELOPER.md",
            "docs/sdk-baseline.json",
            "docs/ga-container.json",
            "metadata.json",
            "pyproject.toml",
            "holoscan_multimedia",
        ):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)

    def test_drift_is_detected_without_writing_and_can_be_regenerated(self):
        image = self.root / "docs/ga-container.json"
        image.write_text(image.read_text().replace("v5.1.0", "v5.1.1"))
        before = (self.root / "README.md").read_bytes()
        self.assertEqual(sync.synchronize(self.root), ["README.md", "DEVELOPER.md"])
        self.assertEqual((self.root / "README.md").read_bytes(), before)
        sync.synchronize(self.root, write=True)
        self.assertEqual(sync.synchronize(self.root), [])

    def test_missing_duplicate_and_unbalanced_markers_fail(self):
        original = (self.root / "README.md").read_text()
        for text in (
            original.replace("<!-- module-docs:sdk-source -->", ""),
            original + "\n<!-- module-docs:sdk-source -->\n<!-- /module-docs:sdk-source -->\n",
            original.replace("<!-- /module-docs:sdk-source -->", ""),
            original.replace("<!-- module-docs:sdk-source -->", "<!-- module-docs: sdk-source -->"),
        ):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                sync.rewrite(self.root, text, sync.DOCUMENTS["README.md"])

    def test_invalid_later_document_does_not_partially_write(self):
        baseline = self.root / "docs/sdk-baseline.json"
        baseline.write_text('{"sdk_source_tag": "v5.2.0", "availability": "planned"}\n')
        path = self.root / "DEVELOPER.md"
        path.write_text(path.read_text().replace("<!-- /module-docs:sdk-source -->", ""))
        before = (self.root / "README.md").read_bytes()
        with self.assertRaises(ValueError):
            sync.synchronize(self.root, write=True)
        self.assertEqual((self.root / "README.md").read_bytes(), before)

    def test_unpinned_image_is_rejected(self):
        (self.root / "docs/ga-container.json").write_text(
            json.dumps(
                {
                    "planned_sdk_image": "nvcr.io/nvidia/clara-holoscan/holoscan:latest",
                }
            )
        )
        with self.assertRaises(ValueError):
            sync.synchronize(self.root)

    def test_planned_source_and_public_image_are_not_called_published(self):
        self.assertIn("planned", sync.render(self.root, "sdk-source"))
        self.assertNotIn("The published SDK", sync.render(self.root, "sdk-source"))
        self.assertIn(
            "not an available development input", sync.render(self.root, "sdk-public-image")
        )

    def test_planned_image_record_uses_camera_schema(self):
        path = self.root / "docs/ga-container.json"
        data = json.loads(path.read_text())
        data["image"] = data["planned_sdk_image"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "only planned_sdk_image"):
            sync.render(self.root, "sdk-public-image")

    def test_wrapper_default_is_read_from_literal_not_planned_image(self):
        before = sync.render(self.root, "sdk-default-image")
        image = self.root / "docs/ga-container.json"
        image.write_text(image.read_text().replace("v5.1.0", "v5.1.1"))
        self.assertEqual(sync.render(self.root, "sdk-default-image"), before)
        wrapper = self.root / "holoscan_multimedia"
        wrapper.write_text(wrapper.read_text().replace("v5.1.0-cuda13", "v5.1.2-cuda13"))
        self.assertIn("v5.1.2-cuda13", sync.render(self.root, "sdk-default-image"))

    def test_ambiguous_wrapper_default_is_rejected(self):
        wrapper = self.root / "holoscan_multimedia"
        wrapper.write_text(wrapper.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "one literal"):
            sync.render(self.root, "sdk-default-image")


if __name__ == "__main__":
    unittest.main()
