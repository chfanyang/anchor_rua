"""CPU tests with analytically specified pixels and camera poses."""

import unittest

import numpy as np

from ..core.rgb_geometry import (
    build_local_frame,
    project_3d_to_2d,
    ray_table_intersection,
    triangulate_points,
)
from ..core.types import CameraFrame, checked_pose


def camera(x):
    T = np.eye(4)
    T[0, 3] = x
    K = np.array([[600, 0, 320], [0, 620, 240], [0, 0, 1]])
    return CameraFrame(str(x), np.zeros((480, 640, 3), np.uint8), K, T)


class GeometryTests(unittest.TestCase):
    def test_optical_axes_and_plane(self):
        cam = camera(0.1)
        np.testing.assert_allclose(project_3d_to_2d([0.2, 0.1, 2], cam), [350, 271, 2])
        np.testing.assert_allclose(ray_table_intersection(350, 271, cam, ([0, 0, 1], -2)), [0.2, 0.1, 2])
        for plane in [([0, 0, 1], 2), ([1, 0, 0], 1)]:
            with self.assertRaises(ValueError):
                ray_table_intersection(320, 240, cam, plane)

    def test_known_pixels_and_noisy_third_view(self):
        views = [(camera(0), (380.0, 271.0)), (camera(0.4), (260.0, 271.0))]
        point, residual = triangulate_points(views)
        np.testing.assert_allclose(point, [0.2, 0.1, 2.0])
        self.assertLess(residual, 1e-8)
        point, residual = triangulate_points(views + [(camera(0.2), (321.0, 270.0))])
        self.assertLess(np.linalg.norm(point - [0.2, 0.1, 2.0]), 0.003)
        self.assertLess(residual, 1.0)

    def test_reject_degenerate_and_inconsistent_views(self):
        a = (camera(0), (320, 240))
        for views in [
            [a],
            [a, a],
            [a, (camera(0.2), (320, 240))],
            [a, (camera(0.2), (420, 240))],
            [a, (camera(0.2), (220, 270))],
        ]:
            with self.subTest(views=len(views)), self.assertRaises(ValueError):
                triangulate_points(views)

    def test_local_axes(self):
        np.testing.assert_allclose(build_local_frame([0, 0, 0], [1, 0, 0]), np.eye(4))
        tilted = checked_pose(build_local_frame([1, 2, 3], [2, 2, 4]))
        np.testing.assert_allclose(tilted[:3, 0], np.array([1, 0, 1]) / np.sqrt(2))
        rolled = checked_pose(build_local_frame([1, 2, 3], [2, 2, 3], p3=[1, 4, 3]))
        np.testing.assert_allclose(rolled[:3, 2], [0, 1, 0])
        vertical = checked_pose(build_local_frame([0, 0, 0], [0, 0, 1], fallback_axis=[0, 2, 1]))
        np.testing.assert_allclose(vertical[:3, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            build_local_frame([0, 0, 0], [0, 0, 0])
