"""Determine which circles intersect with which rectangles."""

__all__ = ["circles_intersect_rectangles"]

import numpy as np
import numpy.typing as npt


def circles_intersect_rectangles(
    circle_centers: npt.NDArray,
    circle_radii: npt.NDArray,
    rectangle_starts: npt.NDArray,
    rectangle_widths: npt.NDArray,
) -> npt.NDArray[np.bool_]:
    r"""
    Given a set of circles and a set of rectangles, tests which circles intersect with which rectangles.

    Args:
        circle_centers: Coordinates of the center of each circle.
        circle_radii: Radii of the circles.
        rectangle_starts: Coordinates of the lower left corner of each rectangle.
        rectangle_widths: Widths of each rectangle along each dimension.

    Returns: Boolean array indicating which circle intersects which rectangle.

    Raises:
        ValueError: If :code:`circle_centers` and :code:`circle_radii` or :code:`rectangle_starts` and
            :code:`rectangle_widths` have different lengths.
        ValueError: If :code:`circle_centers`, :code:`rectangle_starts`, and :code:`rectangle_widths` differ in the
            number of coordinate dimensions.

    Shape:
        - | :attr:`circle_centers`: :math:`(N_C, D)`
        - | :attr:`circle_radii`: :math:`(N_C)`
        - | :attr:`rectangle_starts`: :math:`(N_R, D)`
        - | :attr:`rectangle_widths`: :math:`(N_R, D)`
        - | Output: :math:`(N_C, N_R)`
          |
          | where
          |
          | :math:`N_C = \text{ number of circles}`
          | :math:`N_R = \text{ number of rectangles}`
          | :math:`D = \text{ number of coordinate dimensions}`
    """

    if len(circle_centers) != len(circle_radii):
        raise ValueError("A different number of circle centers and circle radii was specified.")

    if len(rectangle_starts) != len(rectangle_widths):
        raise ValueError("A different number of rectangle border points and rectangle widths was specified.")

    if circle_centers.shape[1] != rectangle_starts.shape[1] or circle_centers.shape[1] != rectangle_widths.shape[1]:
        raise ValueError("The circles and rectangles must have same number of coordinate dimensions.")

    num_circles = len(circle_centers)
    num_rectangles = len(rectangle_starts)

    circle_centers_exp = np.expand_dims(circle_centers, 1).repeat(num_rectangles, axis=1)  # (C, R, D)
    rectangle_starts_exp = np.expand_dims(rectangle_starts, 0).repeat(num_circles, axis=0)  # (C, R, D)
    rectangle_widths_exp = np.expand_dims(rectangle_widths, 0).repeat(num_circles, axis=0)  # (C, R, D)

    test_points = np.expand_dims(circle_centers, 1).repeat(num_rectangles, axis=1)  # (C, R, D)
    mask = circle_centers_exp < rectangle_starts_exp
    test_points[mask] = rectangle_starts_exp[mask]
    mask = circle_centers_exp > rectangle_starts_exp + rectangle_widths_exp
    test_points[mask] = rectangle_starts_exp[mask] + rectangle_widths_exp[mask]

    distances = np.linalg.norm(circle_centers_exp - test_points, axis=-1)  # (C, R)

    return distances <= np.expand_dims(circle_radii, axis=-1)
