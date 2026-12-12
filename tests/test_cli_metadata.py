"""Validate shipped CLI metadata through argparse, without opening a store."""

import argparse
from pathlib import Path
import unittest

import yaml


class CliMetadataTest(unittest.TestCase):
    def test_manifest_description_can_register_a_top_level_command(self):
        manifest_path = Path(__file__).resolve().parents[1] / "plugin.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        parser = argparse.ArgumentParser(prog="hermes")
        commands = parser.add_subparsers(dest="command")
        commands.add_parser(
            manifest["name"],
            help=manifest["description"],
            description=manifest["description"],
        )
        self.assertIn(manifest["name"], parser.format_help())
        self.assertEqual(
            parser.parse_args([manifest["name"]]).command,
            manifest["name"],
        )


if __name__ == "__main__":
    unittest.main()
