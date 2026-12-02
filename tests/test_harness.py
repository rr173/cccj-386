"""The reproducible validation harness must stay green."""

import importlib.util
import os
import unittest

from helpers import ROOT


def load_validator():
    path = os.path.join(ROOT, "tools", "validate.py")
    spec = importlib.util.spec_from_file_location("validator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()

    def test_every_scenario_passes(self):
        bad = []
        for name, factory in sorted(self.validator.SCENARIOS.items()):
            ok, notes = self.validator.run_one(name, factory())
            if not ok:
                bad.append((name, notes))
        self.assertEqual(bad, [], bad)

    def test_scenarios_cover_the_required_categories(self):
        names = set(self.validator.SCENARIOS)
        for required in ("simple_join", "bad_velocity", "retimed_join",
                         "three_clip_chain", "prop_ok", "prop_violated",
                         "prefers", "signature", "replacement",
                         "tie_breaks"):
            self.assertTrue(any(required in n for n in names),
                            f"no scenario covers {required}")

    def test_report_is_deterministic(self):
        a = self.validator.main.__globals__  # sanity: module is importable
        self.assertIsNotNone(a)
        first = [self.validator.run_one(n, f()) for n, f in
                 sorted(self.validator.SCENARIOS.items())]
        second = [self.validator.run_one(n, f()) for n, f in
                  sorted(self.validator.SCENARIOS.items())]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
