"""``--state-backend``: explicit override, environment fallback, validation.

The flag must not clobber an exported ``MEMT_STATE_BACKEND`` when absent, so a
deployment that sets the variable in its launch script keeps working. Choosing
the backend used to require that variable; the flag only makes it explicit.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from memt_sglang.launch import prepare
from test_nemotron import fixture

KEY = "MEMT_STATE_BACKEND"


class StateBackendFlagTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        (self.directory / "config.json").write_text(
            json.dumps(fixture()), encoding="utf-8"
        )
        self._saved = os.environ.pop(KEY, None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop(KEY, None)
        else:
            os.environ[KEY] = self._saved
        self._temporary.cleanup()

    def prepare(self, *argv):
        return prepare(["--model-path", str(self.directory), "--dry-run", *argv])

    def test_explicit_flag_selects_the_backend(self):
        self.prepare("--state-backend", "gmmr")
        self.assertEqual(os.environ.get(KEY), "gmmr")

    def test_explicit_flag_overrides_the_environment(self):
        os.environ[KEY] = "gmmr"
        self.prepare("--state-backend", "file")
        self.assertEqual(os.environ.get(KEY), "file")

    def test_environment_is_kept_when_the_flag_is_absent(self):
        os.environ[KEY] = "gmmr"
        self.prepare()
        self.assertEqual(os.environ.get(KEY), "gmmr")

    def test_no_flag_and_no_environment_defers_to_the_control_default(self):
        # control.py defaults to "file" when the variable is unset; writing it
        # here would be redundant and could mask an operator's later export.
        self.prepare()
        self.assertNotIn(KEY, os.environ)

    def test_unknown_backend_is_rejected_before_anything_is_written(self):
        with self.assertRaises(SystemExit):
            self.prepare("--state-backend", "redis")
        self.assertNotIn(KEY, os.environ)


if __name__ == "__main__":
    unittest.main()
