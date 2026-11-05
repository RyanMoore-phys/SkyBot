"""ASS-024: a completed analysis command must leave a usable result record.

CPU-only fake subprocesses. Run: PYTHONPATH=. venv/bin/python tests/campaign/_campaign_report_smoke.py
"""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.campaign import Campaign


class AnalysisReports(unittest.TestCase):
    def analyze(self, content):
        with tempfile.TemporaryDirectory() as d:
            app = Campaign.__new__(Campaign)
            app.c = SimpleNamespace(analysis=str(Path(d)/'analysis'), py=sys.executable, code=d)
            app.by_id = {'runs': {'root': d}}
            app.state = {'created': '2026-10-30'}
            saved = {}
            app.set = lambda sid, **kw: saved.update(kw)
            app.log = lambda message: None
            def command(*args, **kwargs):
                if content is not None:
                    (Path(d)/'analysis'/'report'/'record.json').write_text(content)
                return SimpleNamespace(returncode=0, stdout='', stderr='')
            stage = dict(id='report', base='runs', changed='runs', test_type='T2',
                         arm_base='cut', arm_changed='connected', title_text='fixture')
            with patch('tools.campaign.subprocess.run', side_effect=command):
                app.analyze(stage)
            return saved

    def test_missing_report_is_failed(self):
        self.assertEqual(self.analyze(None)['status'], 'failed')

    def test_malformed_report_is_failed(self):
        self.assertEqual(self.analyze('{partial')['status'], 'failed')
        self.assertEqual(self.analyze('{}')['status'], 'failed')

    def test_empty_record_is_visible_and_keeps_run_completion(self):
        result = self.analyze(json.dumps({'seeds': [], 'per_seed': []}))
        self.assertEqual(result['status'], 'done')
        self.assertTrue(result['empty'])

    def test_scored_record_is_visible(self):
        result = self.analyze(json.dumps({'seeds': [1], 'per_seed': [{'seed': 1, 'd': 0.0}]}))
        self.assertEqual(result['status'], 'done')
        self.assertFalse(result['empty'])

    def test_mismatched_seed_details_are_failed(self):
        result = self.analyze(json.dumps({'seeds': [1], 'per_seed': []}))
        self.assertEqual(result['status'], 'failed')
        self.assertNotEqual(result['rc'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
