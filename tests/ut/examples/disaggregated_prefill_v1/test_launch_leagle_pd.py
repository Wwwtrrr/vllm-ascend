# SPDX-License-Identifier: Apache-2.0
"""Check the P/D wire mode without importing the Ascend runtime."""

import json
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[4] / "examples/disaggregated_prefill_v1/launch_leagle_pd.py"


class TestLeaglePDLauncher(unittest.TestCase):
    def test_matching_transfer_modes(self):
        dry_run = [sys.executable, str(LAUNCHER), "dry-run", "--model", "/target", "--draft", "/draft"]
        for flags, direct in (([], True), (["--projected-prefix"], False), (["--no-projected-prefix"], True)):
            with self.subTest(flags=flags):
                commands = subprocess.check_output([*dry_run, "--decode-graph", *flags], text=True)
                prefill, decode, proxy = [shlex.split(line) for line in commands.splitlines()]
                for command, role in ((prefill, "kv_producer"), (decode, "kv_consumer")):
                    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
                    self.assertEqual(transfer["kv_role"], role)
                    extra = transfer["kv_connector_extra_config"]
                    self.assertIs(extra["leagle_transfer_draft_kv"], direct)
                    self.assertIs(extra["use_layerwise"], False)
                self.assertIn("--enforce-eager", prefill)
                compilation = json.loads(decode[decode.index("--compilation-config") + 1])
                self.assertEqual(compilation["cudagraph_mode"], "FULL_DECODE_ONLY")
                self.assertNotIn("--kv-transfer-config", proxy)
