#!/usr/bin/env python3
"""Checks for version comparison and package selection."""

import unittest

from updater import choose_asset, install_kind, is_newer, parse_version


class UpdaterTests(unittest.TestCase):
    def test_parse_version_strips_tag_prefix(self):
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("1.1"), (1, 1, 0))

    def test_newer_release(self):
        self.assertTrue(is_newer("1.1.1", "1.1.0"))
        self.assertTrue(is_newer("v1.2.0", "1.1.9"))
        self.assertFalse(is_newer("1.1.0", "1.1.0"))
        self.assertFalse(is_newer("1.0.9", "1.1.0"))

    def test_choose_asset_by_suffix(self):
        assets = [
            {"name": "DroneDEM-1.2.0-macOS-arm64.zip"},
            {"name": "DroneDEM-1.2.0-windows-x64.zip"},
        ]
        mac = choose_asset(assets, "-macOS-arm64.zip")
        windows = choose_asset(assets, "-windows-x64.zip")
        missing = choose_asset(assets, "-linux.zip")
        self.assertEqual(mac["name"], "DroneDEM-1.2.0-macOS-arm64.zip")
        self.assertEqual(windows["name"], "DroneDEM-1.2.0-windows-x64.zip")
        self.assertIsNone(missing)

    def test_source_checkout_is_developer(self):
        self.assertEqual(install_kind(), "developer")


if __name__ == "__main__":
    unittest.main()
