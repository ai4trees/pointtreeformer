"""Utilities for generating test data."""

__all__ = ["generate_circle_points", "generate_ellipse_points", "generate_grid_points", "generate_test_point_cloud"]

import random
from typing import Dict, List, Union, Tuple, TypedDict

import numpy as np
import numpy.typing as npt
import spconv.pytorch as spconv
import torch


TreeInfo = TypedDict(
    "TreeInfo", {"x": float, "y": float, "trunk_height": float, "trunk_radius": float, "crown_width": float}
)


def generate_random_sparse_conv_tensor(
    features: int, batch_size: int, points_per_batch: int, spatial_shape: List[int], device: torch.device
) -> spconv.SparseConvTensor:
    r"""
    Creates a :code:`SparseConvTensor` filled with random values based on the parameters.

    Args:
        features: Number of features each voxel has.
        batch_size: Number of batches the tensor should consist of.
        points_per_batch: Number of points each batch from the tensor should have.
        spatial_shape: The extends that the voxel grid should have. Must be three-dimensional.
        device: The device the individual tensors should be stored on.

    Returns:
        A tensor with the following properties:
        - The batch size is the same as :code:`batch_size`.
        - The spatial shape is the same as :code: `spatial_shape`.
        - The features have the shape :code:`(points_per_batch * batch_size, features)`
        - The indices have the shape :code:`(points_per_batch * batch_size, 4)`
        - For each voxel :code:`v = (x, y, z, b)` the expressions :code:`0 <= x < spatial_shape[0]`,
          :code:`0 <= y < spatial_shape[1]`, :math:`0 <= z < spatial_shape[2]`, and
          :code:`0 <= b < batch_size` hold.
    """
    voxel_coords_list = []
    for _ in range(batch_size):
        voxel_coords_list.extend(
            random.sample(
                [
                    (x, y, z, 0)
                    for x in range(spatial_shape[0])
                    for y in range(spatial_shape[1])
                    for z in range(spatial_shape[2])
                ],
                points_per_batch,
            )
        )

    voxel_coords = torch.tensor(voxel_coords_list, dtype=torch.long, device=device)
    voxel_features = torch.randn(points_per_batch * batch_size, features).to(device)
    voxel_coords[points_per_batch:, 3] = 1
    tensor = spconv.SparseConvTensor(voxel_features, voxel_coords.int(), spatial_shape, batch_size)
    return tensor


def generate_circle_points(  # pylint: disable=too-many-locals
    circles: npt.NDArray[np.float64],
    min_points: int,
    max_points: int,
    add_noise_points: bool = False,
    seed: int = 0,
    variance: Union[float, npt.NDArray[np.float64]] = 0,
) -> npt.NDArray[np.float64]:
    """
    Generates a set of 2D points that are randomly sampled around the outlines of the specified circles.

    Args:
        circles: Parameters of the circles from which to sample (in the following order: x-coordinate of the center,
            y-coordinate of the center, radius).
        min_points: Minimum number of points to sample from each circle.
        max_points: Maximum number of points to sample from each circle.
        add_noise_points: Whether randomly placed noise points not sampled from a circle should be added to the set
            of 2D points. Defaults to :code:`False`.
        seed: Random seed. Defaults to 0.
        variance: Variance of the distance of the sampled points to the circle outlines. Can be either a scalar
            value or an array of values whose length is equal to the length of :code:`circles`.

    Returns:
        X- and y-coordinates of the generated 2D points.

    Raises:
        ValueError: If :code:`variance` is an arrays whose length is not equal to the length of :code:`circles`.
    """
    xy = []
    random_generator = np.random.default_rng(seed=seed)

    if isinstance(variance, np.ndarray) and len(variance) != len(circles):
        raise ValueError("Length of variance must be equal to the number of circles.")

    for circle_idx, circle in enumerate(circles):
        num_points = int(random_generator.uniform(min_points, max_points))

        angles = np.linspace(0, 2 * np.pi, num_points)
        point_radii = np.full(num_points, fill_value=circle[2], dtype=np.float64)

        if isinstance(variance, (float, int)):
            current_variance = float(variance)
        else:
            current_variance = variance[circle_idx]

        point_radii += random_generator.normal(0, current_variance, num_points)

        x = point_radii * np.cos(angles)
        y = point_radii * np.sin(angles)
        xy.append(np.column_stack([x, y]) + circle[:2])

    if add_noise_points:
        num_points = int(random_generator.uniform(min_points * 0.1, max_points * 0.1))
        min_xy = (circles[:, :2] - circles[:, 2]).min(axis=0)
        max_xy = (circles[:, :2] + circles[:, 2]).max(axis=0)
        noise_points = random_generator.uniform(min_xy, max_xy, (num_points, 2))
        xy.append(noise_points)

    return np.concatenate(xy)


def generate_ellipse_points(  # pylint: disable=too-many-locals
    ellipses: npt.NDArray[np.float64],
    min_points: int,
    max_points: int,
    add_noise_points: bool = False,
    seed: int = 0,
    variance: Union[float, npt.NDArray[np.float64]] = 0,
) -> npt.NDArray[np.float64]:
    """
    Generates a set of 2D points that are randomly sampled around the outlines of the specified ellipses.

    Args:
        ellipses: Parameters of the ellipses from which to sample (in the following order: x-coordinate of the center,
            y-coordinate of the center, radius along the semi-major axis, radius along the semi-minor axis, and the
            counterclockwise angle of rotation from the x-axis to the semi-major axis of the ellipse).
        min_points: Minimum number of points to sample from each ellipse.
        max_points: Maximum number of points to sample from each ellipse.
        add_noise_points: Whether randomly placed noise points not sampled from a ellipse should be added to the set
            of 2D points. Defaults to :code:`False`.
        seed: Random seed. Defaults to 0.
        variance: Variance of the distance of the sampled points to the ellipse outlines. Can be either a scalar
            value or an array of values whose length is equal to the length of :code:`ellipses`.

    Returns:
        X- and y-coordinates of the generated 2D points.

    Raises:
        ValueError: If :code:`variance` is an arrays whose length is not equal to the length of :code:`ellipses`.
    """

    xy = []
    random_generator = np.random.default_rng(seed=seed)

    if isinstance(variance, np.ndarray) and len(variance) != len(ellipses):
        raise ValueError("Length of variance must be equal to the number of ellipses.")

    for ellipse_idx, ellipse in enumerate(ellipses):

        num_points = int(random_generator.uniform(min_points, max_points))

        # to equally distribute the sampled points over the outline of the ellipse, the sampling density is
        # based on the rate-of-change of the ellipse's arc length
        # see https://math.stackexchange.com/questions/3710402/generate-random-points-on-perimeter-of-ellipse
        theta_lookup = np.linspace(0, 2 * np.pi, num_points * 10)

        derivative_arc_len_angle = np.sqrt(
            ellipse[2] ** 2 * np.sin(theta_lookup) ** 2 + ellipse[3] ** 2 * np.cos(theta_lookup) ** 2
        )
        cumulative_distribution = (derivative_arc_len_angle).cumsum()
        cumulative_distribution = cumulative_distribution / cumulative_distribution[-1]

        theta = np.linspace(0, 1, num_points)
        lookup_indices = np.empty(len(theta), dtype=np.int64)

        for idx, theta_val in enumerate(theta):
            lookup_idx = min((theta_val >= cumulative_distribution).sum(), len(cumulative_distribution) - 1)
            lookup_indices[idx] = lookup_idx

        theta_corrected = theta_lookup[lookup_indices]

        point_major_radii = np.full(num_points, fill_value=ellipse[2], dtype=np.float64)
        point_minor_radii = np.full(num_points, fill_value=ellipse[3], dtype=np.float64)

        if isinstance(variance, (float, int)):
            current_variance = float(variance)
        else:
            current_variance = variance[ellipse_idx]

        point_major_radii += random_generator.normal(0, current_variance, num_points)
        point_minor_radii += random_generator.normal(0, current_variance, num_points)

        x = point_major_radii * np.cos(theta_corrected)
        y = point_minor_radii * np.sin(theta_corrected)

        rotation_matrix = np.array(
            [[np.cos(ellipse[4]), np.sin(ellipse[4])], [-np.sin(ellipse[4]), np.cos(ellipse[4])]]
        )
        current_xy = np.matmul(np.column_stack([x, y]), rotation_matrix)
        current_xy = current_xy + ellipse[:2]

        xy.append(current_xy)

    if add_noise_points:
        num_points = int(random_generator.uniform(min_points * 0.1, max_points * 0.1))
        min_xy = (ellipses[:, :2] - ellipses[:, 2]).min(axis=0)
        max_xy = (ellipses[:, :2] + ellipses[:, 2]).max(axis=0)
        noise_points = random_generator.uniform(min_xy, max_xy, (num_points, 2))
        xy.append(noise_points)

    return np.concatenate(xy)


def generate_grid_points(num_points: Tuple[int, ...], point_spacing: float) -> npt.NDArray[np.float64]:
    """
    Generates a set of 2D points that are regularly spaced.

    Args:
        num_points: Number of points to generate along each coordinate dimension.
        point_spacing: Spacing of the points to be generated.

    Returns:
        X- and y-coordinates of the generated 2D points.
    """

    coord_dims = []

    for n_dim in num_points:
        coord_dims.append(np.arange(n_dim).astype(np.float64) * point_spacing)

    mesh_coords = np.meshgrid(*coord_dims)

    return np.column_stack([x.flatten() for x in mesh_coords])


def generate_test_point_cloud(  # pylint: disable=too-many-locals
    trees: List[TreeInfo], point_spacing: float = 0.05
) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, Dict[str, int], Dict[int, str]]:

    class_to_id = {"terrain": 0, "trunk": 1, "crown": 2}
    id_to_class = {value: key for key, value in class_to_id.items()}

    intensity_map = {
        "terrain": 1000,
        "trunk": 5000,
        "crown": 1000,
    }

    xyz = []
    intensities = []
    classification = []
    instance_ids = []
    instance_offsets = []

    # generate terrain point clouds
    ground_plane = generate_grid_points((10 / point_spacing, 10 / point_spacing), point_spacing)
    ground_plane = np.column_stack([ground_plane, np.zeros(len(ground_plane), dtype=np.float64)])

    xyz.append(ground_plane)
    classification.append(np.full(len(ground_plane), fill_value=class_to_id["terrain"], dtype=np.int64))
    instance_ids.append(np.full(len(ground_plane), fill_value=-1, dtype=np.int64))
    instance_offsets.append(np.full((len(ground_plane), 3), fill_value=-1, dtype=np.float64))
    intensities.append(np.random.randn(len(ground_plane)) + intensity_map["terrain"])

    # generate tree point clouds
    points_per_layer = 100

    for tree_id, tree in enumerate(trees):
        num_trunk_layers = int(np.ceil(tree["trunk_height"] / point_spacing))
        trunk: List[float] = []
        for layer in range(num_trunk_layers):
            layer_height = layer * point_spacing
            layer_points = generate_circle_points(
                np.array([[tree["x"], tree["y"], tree["trunk_radius"]]]),
                min_points=points_per_layer,
                max_points=points_per_layer,
                variance=0.01,
                seed=layer,
            )
            layer_points = np.column_stack(
                (layer_points, np.full(len(layer_points), fill_value=layer_height, dtype=np.float64))
            )
            trunk.extend(layer_points)

        xyz.append(trunk)
        classification.append(np.full(len(trunk), fill_value=class_to_id["trunk"], dtype=np.int64))
        instance_ids.append(np.full(len(trunk), fill_value=tree_id, dtype=np.int64))
        instance_offsets.append(np.array([tree["x"], tree["y"], 1], dtype=np.float64) - trunk)
        intensities.append(np.random.randn(len(trunk)) + intensity_map["trunk"])

        crown_points = np.ceil(tree["crown_width"] / point_spacing)
        crown = generate_grid_points((crown_points, crown_points, crown_points), point_spacing)
        crown[:, :2] += np.array([tree["x"], tree["y"]], dtype=np.float64) - tree["crown_width"] / 2
        crown[:, 2] += tree["trunk_height"] + point_spacing

        xyz.append(crown)
        classification.append(np.full(len(crown), fill_value=class_to_id["crown"], dtype=np.int64))
        instance_ids.append(np.full(len(crown), fill_value=tree_id, dtype=np.int64))
        instance_offsets.append(np.array([tree["x"], tree["y"], 1], dtype=np.float64) - crown)
        intensities.append(np.random.randn(len(crown)) + intensity_map["crown"])

    return (
        np.concatenate(xyz),
        np.concatenate(classification),
        np.concatenate(instance_ids),
        np.concatenate(instance_offsets),
        np.concatenate(intensities),
        class_to_id,
        id_to_class,
    )
