import unittest

import numpy as np

from deepmimic.data.loader import POSE_DIM, load_clip, pose_slices

# Paper Table 2, T_cycle in seconds.
PAPER_CYCLE_TIME = {"walk": 1.26, "run": 0.80, "spinkick": 1.28, "backflip": 1.75}


class MotionLoaderTests(unittest.TestCase):
    def test_cycle_times_match_table_2(self):
        for name, expected in PAPER_CYCLE_TIME.items():
            with self.subTest(clip=name):
                clip = load_clip(name)
                self.assertAlmostEqual(clip["cycle_time"], expected, delta=0.02)
                self.assertAlmostEqual(
                    clip["cycle_time"], (len(clip["frames"]) - 1) * clip["frame_dt"], places=4)

    def test_shapes_dtype_and_loop_flags(self):
        expected_loop = {"walk": True, "run": True, "spinkick": False, "backflip": False}
        for name, loop in expected_loop.items():
            with self.subTest(clip=name):
                clip = load_clip(name)
                self.assertEqual(set(clip), {"frames", "frame_dt", "loop", "cycle_time"})
                self.assertEqual(clip["frames"].dtype, np.float32)
                self.assertEqual(clip["frames"].shape[1], POSE_DIM)
                self.assertIs(clip["loop"], loop)

    def test_quaternions_are_unit_length(self):
        slices = pose_slices()
        clip = load_clip("walk")
        for name, sl in slices.items():
            if sl.stop - sl.start == 4:
                norms = np.linalg.norm(clip["frames"][:, sl], axis=1)
                np.testing.assert_allclose(norms, 1.0, atol=1e-3, err_msg=name)

    def test_unknown_clip_rejected(self):
        with self.assertRaises(ValueError):
            load_clip("moonwalk")


if __name__ == "__main__":
    unittest.main()
