"""Local regressions for ASS-022 CL-16/17. No games, cluster or paid provider."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from developmental_ai.cluster.configuration import prepare_doom_config, preflight_doom_assets
from developmental_ai.cluster.observation import local_report
from developmental_ai.cluster.service import Application
from developmental_ai.cluster.store import Budget


def config(rom):
    return {"parallel_envs": {"streams": [{"backend": "vizdoom", "game_cfg": {"rom": rom}}]}}


class Fixes(unittest.TestCase):
    def test_paths_prepared_before_hashing_without_mutating_learning_options(self):
        original = config("roms/doom/freedoom2.wad")
        original["loop"] = {"resume_components": []}
        original["parallel_envs"]["streams"].append(config("/assets/doom/other.wad")["parallel_envs"]["streams"][0])
        prepared = prepare_doom_config(original)
        self.assertEqual([s["game_cfg"]["rom"] for s in prepared["parallel_envs"]["streams"]],
                         ["/assets/doom/freedoom2.wad", "/assets/doom/other.wad"])
        self.assertEqual(original["parallel_envs"]["streams"][0]["game_cfg"]["rom"], "roms/doom/freedoom2.wad")
        self.assertEqual(prepared["loop"], original["loop"])

    def test_invalid_asset_paths_and_streams_rejected(self):
        for rom in (".", "", "roms", "../secret", "doom/../secret", "/outside/a.wad", "/assets"):
            with self.subTest(rom=rom), self.assertRaises(ValueError):
                prepare_doom_config(config(rom))
        for value in ({}, None, {"parallel_envs": {"streams": [{"backend": "minecraft"}]}}):
            with self.assertRaises(ValueError):
                prepare_doom_config(value)

    def test_asset_availability_checked_without_starting_game(self):
        with tempfile.TemporaryDirectory() as d:
            wad = Path(d) / "test.wad"
            with self.assertRaises(ValueError):
                preflight_doom_assets(config(str(wad)))
            wad.touch()
            with self.assertRaises(ValueError):
                preflight_doom_assets(config(str(wad)))
            wad.write_bytes(b"fixture-only-not-a-real-wad")
            preflight_doom_assets(config(str(wad)))
            with self.assertRaises(ValueError):
                preflight_doom_assets(config("roms/doom/test.wad"))

    def test_failure_without_heartbeat_still_warns(self):
        self.assertEqual(local_report({"run_id": "one", "state": "failed"})["status"], "warning")

    def test_free_reports_preserve_paid_cooldown_across_restart(self):
        calls = []
        def provider(body):
            calls.append(body)
            return {"status": "completed", "usage": {"input_tokens": 200, "output_tokens": 100},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text":
                        json.dumps({"status": "ok", "finding": "fixture", "uncertainty": "fixture"})}]}]}
        with tempfile.TemporaryDirectory() as d:
            Budget(Path(d) / "budget.sqlite", initialize=True)
            identities = {hashlib.sha256(b"test").hexdigest(): "observer"}
            app = Application("gateway", d, identities, provider)
            app.budget.enable_after_reconciliation()
            value = {"run_id": "one", "state": "running", "metrics": {"steps": 1}}
            def send(at, payload):
                with patch("developmental_ai.cluster.service.time.time", return_value=at):
                    return app.handle("POST", "/observe", "test", payload)[1]
            self.assertEqual(send(10000, value)["source"], "model")
            failed = dict(value, state="failed")
            self.assertEqual(send(10600, failed)["source"], "local")
            self.assertEqual(send(10601, failed)["skipped"], True)
            self.assertEqual(len(calls), 1)
            app = Application("gateway", d, identities, provider)
            app.budget.enable_after_reconciliation()
            self.assertEqual(send(11000, dict(value, metrics={"steps": 2}))["source"], "local")
            saved = json.loads((Path(d) / "last_observation.json").read_text())
            self.assertEqual(saved["paid_at"], 10000)
            self.assertEqual(send(11800, dict(value, metrics={"steps": 3}))["source"], "model")
            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
