import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from py_simple_go_icp_interface import main


CUSTOM_SETTINGS = {
    "MSEThresh": 0.000123,
    "transMinX": -0.35,
    "transMinY": -0.25,
    "transMinZ": -0.15,
    "transWidth": 0.9,
}


class SearchSettingsTest(unittest.TestCase):
    def setUp(self):
        self.reference = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])

    def call_raw(self, **settings):
        def write_legacy_solver_output(_executable, args, print_output):
            Path(args[-1]).write_text(
                "1 0 0\n0 1 0\n0 0 1\n0\n0\n0\n", encoding="utf-8")
            return 0

        with mock.patch.object(main, "compile_go_icp"), mock.patch.object(
                main, "save_config_txt") as save_config, mock.patch.object(
                main, "run_executable", side_effect=write_legacy_solver_output):
            main.go_icp_match_raw(
                self.reference,
                self.reference.copy(),
                random_seed=0,
                print_output=False,
                **settings,
            )
        return save_config.call_args.args

    def test_raw_defaults_are_unchanged(self):
        config_args = self.call_raw()
        self.assertEqual(config_args[:9], (
            0.000010,
            -3.141593, -3.141593, -3.141593, 6.283185,
            -0.100000, -0.100000, -0.100000, 0.200000,
        ))

    def test_raw_settings_reach_config_writer(self):
        config_args = self.call_raw(**CUSTOM_SETTINGS)
        self.assertEqual(config_args[0], CUSTOM_SETTINGS["MSEThresh"])
        self.assertEqual(config_args[5:9], (
            CUSTOM_SETTINGS["transMinX"],
            CUSTOM_SETTINGS["transMinY"],
            CUSTOM_SETTINGS["transMinZ"],
            CUSTOM_SETTINGS["transWidth"],
        ))

    def test_robust_match_forwards_settings(self):
        with mock.patch.object(main, "compile_go_icp"), mock.patch.object(
                main, "LiveChrono"), mock.patch.object(
                main, "go_icp_match_raw",
                return_value=(np.eye(3), np.zeros(3))) as raw_match:
            main.go_icp_match(
                self.reference,
                self.reference.copy(),
                random_seed=0,
                print_output=False,
                n_threads=1,
                **CUSTOM_SETTINGS,
            )

        raw_kwargs = raw_match.call_args.kwargs
        for name, value in CUSTOM_SETTINGS.items():
            self.assertEqual(raw_kwargs[name], value)


if __name__ == "__main__":
    unittest.main()
