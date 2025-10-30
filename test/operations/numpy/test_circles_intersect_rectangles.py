"""Tests for the :code:`pointtorch.operations.np.circles_intersect_rectangles` method."""

import numpy as np
import pytest

from pointtorch_dev.operations.numpy import circles_intersect_rectangles


class TestCirclesIntersectRectangles:
    """
    Tests for the :code:`pointtorch.operations.np.circles_intersect_rectangles` method.
    """

    def test_intersection(self):
        circle_centers = np.array([[1, 1], [10, 10]])
        circle_radii = np.array([2, 3])
        rectangle_starts = np.array([[0, 0], [1.5, 0], [0, 1], [1, 1], [100, 0], [10.5, 11]])
        rectangle_widths = np.array([[1, 1], [1, 1], [1, 1], [1, 1], [2, 2], [3, 3]])

        expected_intersections = np.array(
            [[True, True, True, True, False, False], [False, False, False, False, False, True]]
        )

        intersections = circles_intersect_rectangles(circle_centers, circle_radii, rectangle_starts, rectangle_widths)

        np.testing.assert_array_equal(expected_intersections, intersections)

    @pytest.mark.parametrize(
        "circle_centers, circle_radii, rectangle_starts, rectangle_widths",
        [
            (np.array([[1, 1], [2, 2]]), np.array([1]), np.array([[0, 0]]), np.array([[1, 1]])),
            (np.array([[1, 1]]), np.array([1]), np.array([[0, 0]]), np.array([[1, 1], [2, 2]])),
            (np.array([[1, 1]]), np.array([1]), np.array([[0, 0, 0]]), np.array([[1, 1]])),
            (np.array([[1, 1]]), np.array([1]), np.array([[0, 0]]), np.array([[1, 1, 1]])),
        ],
    )
    def test_invalid_cases(
        self,
        circle_centers: np.ndarray,
        circle_radii: np.ndarray,
        rectangle_starts: np.ndarray,
        rectangle_widths: np.ndarray,
    ):

        with pytest.raises(ValueError):
            circles_intersect_rectangles(circle_centers, circle_radii, rectangle_starts, rectangle_widths)
