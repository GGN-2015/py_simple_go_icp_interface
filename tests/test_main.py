import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from py_simple_go_icp_interface import main


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "go_icp_output.txt"
EXPECTED_R_NORM = np.array([
    [0.1752528, -0.9086862, -0.3789141],
    [0.6357731, 0.3983168, -0.6611629],
    [0.7517174, -0.1250326, 0.6475243],
])
EXPECTED_T_NORM = np.array([[0.4718134], [0.0602544], [-0.2560252]])


class GoIcpOutputTest(unittest.TestCase):
    def read_transform(self, output_text):
        reference = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ])
        moving = np.array([
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
        ])

        def write_solver_output(_executable, args, print_output):
            Path(args[-1]).write_text(output_text, encoding="utf-8")
            return 0

        with mock.patch.object(main, "compile_go_icp"), mock.patch.object(
                main, "run_executable", side_effect=write_solver_output):
            rotation, translation = main.go_icp_match_raw(
                reference, moving, random_seed=0, print_output=False)

        all_points = np.vstack([reference, moving])
        minimum = all_points.min(axis=0)
        maximum = all_points.max(axis=0)
        center = (minimum + maximum) / 2.0
        scale = max(np.max(maximum - minimum) * 5.0, 1e-8)
        expected_translation = (
            scale * EXPECTED_T_NORM
            + (np.eye(3) - EXPECTED_R_NORM) @ center.reshape(3, 1)
        ).ravel()

        self.assertEqual(rotation.dtype, np.float64)
        self.assertEqual(translation.dtype, np.float64)
        np.testing.assert_array_equal(rotation, EXPECTED_R_NORM)
        np.testing.assert_allclose(
            translation, expected_translation, rtol=0.0, atol=1e-12)

    def test_real_solver_output(self):
        self.read_transform(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_single_row_translation(self):
        output_text = "0.00001\n"
        output_text += "\n".join(
            " ".join(f"{value:.7f}" for value in row)
            for row in EXPECTED_R_NORM
        )
        output_text += "\n" + " ".join(
            f"{value:.7f}" for value in EXPECTED_T_NORM.ravel()
        ) + "\n"
        self.read_transform(output_text)


if __name__ == "__main__":
    unittest.main()
