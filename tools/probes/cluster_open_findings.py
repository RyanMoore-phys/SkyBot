"""Local reproductions of ASS-022 CL-16/17; assert the desired fixed behavior.

Run: venv/bin/python tools/probes/cluster_open_findings.py
These checks failed before the fixes and now serve as regression probes.
They require the repository venv (PyYAML). No learner, game,
cluster or provider is started; child-process launch is intercepted.
"""
import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from developmental_ai.cluster.service import Application
from developmental_ai.cluster.worker import execute
from developmental_ai.cluster.cli import main
from tools.compose_run_config import compose


class LaunchIntercepted(RuntimeError):
    pass


class OpenFindings(unittest.TestCase):
    def test_prepared_config_cli_hash_and_immutable_render(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "source.yaml", Path(directory) / "prepared.yaml"
            source.write_text(yaml.safe_dump({"parallel_envs": {"streams": [
                {"backend": "vizdoom", "game_cfg": {"rom": "roms/doom/freedoom2.wad"}}]}}))
            args = ["cluster", "prepare-doom-config", str(source), "--out", str(target)]
            output = io.StringIO()
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
                main()
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(output.getvalue().strip(), "config_sha256=" + digest)
            self.assertEqual(yaml.safe_load(target.read_text())["parallel_envs"]["streams"][0]["game_cfg"]["rom"],
                             "/assets/doom/freedoom2.wad")
            with patch.object(sys, "argv", args), self.assertRaises(FileExistsError):
                main()
            output = io.StringIO()
            with patch.object(sys, "argv", ["cluster", "render-config", str(target)]), contextlib.redirect_stdout(output):
                main()
            rendered = json.loads(output.getvalue())
            self.assertTrue(rendered["immutable"])
            self.assertEqual(rendered["data"]["run.yaml"], target.read_text())
            self.assertEqual(rendered["metadata"]["name"], "config-" + digest[:16])

    def test_cl16_missing_doom_asset_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Compose in an empty working directory so no local brain scale
            # file can affect the fixture. Paths to checked-in configs are absolute.
            previous = Path.cwd()
            try:
                os.chdir(root)
                cfg = compose(["doom"], str(ROOT / "configs/minecraft_skybot.yaml"),
                              str(ROOT / "configs/universal.yaml"), str(ROOT / "configs/games"))
            finally:
                os.chdir(previous)
            streams = cfg["parallel_envs"]["streams"]
            original = [stream["game_cfg"]["rom"] for stream in streams]
            print("CL-16 composed ROM fields:", original, flush=True)
            cfg.setdefault("loop", {})["resume_components"] = []
            cfg.setdefault("lifelong", {})["forever"] = False
            missing = root / "assets" / "doom" / "freedoom2.wad"
            self.assertFalse(missing.exists())
            for stream in streams:
                stream["game_cfg"]["rom"] = str(missing)
            config = root / "run.yaml"
            config.write_text(yaml.safe_dump(cfg))
            request = json.loads((ROOT / "deploy/kubernetes/examples/canary-request.json").read_text())
            request.update(environment="doom", config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
            with patch("developmental_ai.cluster.worker.subprocess.Popen",
                       side_effect=LaunchIntercepted("no child process started")) as launch:
                rejection = None
                try:
                    execute(request, 0, 1, root / "work", root / "archive", config, root / "termination")
                except LaunchIntercepted:
                    pass
                except (ValueError, FileNotFoundError) as error:
                    rejection = error
                self.assertFalse(launch.called,
                                 "CL-16: worker attempted trainer launch with a missing configured Doom WAD")
                self.assertIsNotNone(rejection, "missing asset should produce an explicit preflight error")
                self.assertFalse((root / "work").exists(), "preflight must leave the run retryable")
            missing.parent.mkdir(parents=True)
            missing.write_bytes(b"fixture-only-not-a-real-wad")
            with patch("developmental_ai.cluster.worker.subprocess.Popen",
                       side_effect=LaunchIntercepted("no child process started")) as launch:
                with self.assertRaises(LaunchIntercepted):
                    execute(request, 0, 1, root / "work", root / "archive", config, root / "termination")
                launch.assert_called_once()

    def test_cl17_failure_inside_cooldown_gets_local_report_without_paid_call(self):
        with tempfile.TemporaryDirectory() as directory:
            identities = {hashlib.sha256(b"fixture-token").hexdigest(): "observer"}
            app = Application("gateway", directory, identities)  # no provider/key/ledger needed
            running = {"run_id": "fixture-run", "state": "running",
                       "metrics": {"heartbeat_age_seconds": 0}}
            with patch("developmental_ai.cluster.service.time.time", side_effect=[10000, 10600]), \
                    patch("developmental_ai.cluster.observation.openai_provider") as paid:
                status, first = app.handle("POST", "/observe", "fixture-token", running)
                self.assertEqual((status, first["source"]), (200, "local"))
                status, second = app.handle("POST", "/observe", "fixture-token", dict(running, state="failed"))
                paid.assert_not_called()
                print("CL-17 failure response:", second, flush=True)
                self.assertEqual(status, 200)
                self.assertFalse(second.get("skipped", False),
                                 "CL-17: failure report was suppressed by the paid-call cooldown")
                self.assertEqual(second.get("source"), "local")
                self.assertEqual(second.get("status"), "warning")


if __name__ == "__main__":
    unittest.main(verbosity=2)
