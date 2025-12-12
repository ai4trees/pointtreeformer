"""View generator based on the Sonata unsupervised pretraining pipeline."""

__all__ = ["MultiViewGenerator"]

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas
from pointtorch import PointCloud
from scipy.spatial import KDTree


class MultiViewGenerator:  # pylint: disable=too-many-instance-attributes
    """
    Generates a set of global and local views of a given point cloud. One global view is declared the principal view,
    and the center points of all views are restricted to be contained in the principal view.

    This implements a slightly altered version of the view generation pipeline
    proposed in `Wu, Xiaoyang and DeTone, Daniel and Frost, Duncan and Shen, Tianwei and Xie, Chris\
    and Yang, Nan and Engel, Jakob and Newcombe, Richard and Zhao, Hengshuang and Straub, Julian.\
    "Sonata: Self-Supervised Learning of Reliable Point Representations" 2025. <https://arxiv.org/abs/2503.16429>`__.

    The original implementation can be found at: https://github.com/Pointcept/Pointcept.

    Args:
        base_tile_radius: Base radius for all point cloud tiles and views. Multiplied with a scale factor to calculate
            view radii.
        num_global_views: Number of global views to generate. Must be at least `1` so a principal view can be generated.
            Defaults to `2`.
        num_local_views: Number of local views to generate. Defaults to `4`.
        num_global_dimensions: Number of dimensions the distance is calculated in while generating global views. For
            example, if it is set to `2`, all global views will be unrestricted in height. Must be between `1` and `3`.
            Defaults to `2`.
        num_local_dimensions: Number of dimensions the distance is calculated in while generating local views. See
            :code:`num_global_dimensions` for further details. Defaults to `3`.
        p_norm: p-norm to use in the distance calculations for selecting points within views. Defaults to´
            :code:`np.inf`, in which case the infinity norm is used.
        global_scale_interval: Interval the scale factors for global view radii are drawn out of. Defaults to
            :math:`(1.2, 1.5)`.
        local_scale_interval: Interval the scale factors for local view radii are drawn out of. Defaults to
            :math:`(0.5, 0.8)`.
        cutoff_intervals: Dictionary mapping column names to cutoff intervals, specifying a percentual of the point
            cloud that the principal view center point may be sampled from. May be used to deal with outliers. Defaults
            to :code:`{}`.
        columns: Columns that should be included in each view. Defaults to :code:`["x", "y", "z"]`.
        universal_transforms: Transforms equally applied to all global views. Defaults to :code:`[]`.
        global_transforms: Transforms individually applied to each global view. Defaults to :code:`[]`.
        local_transforms: Transforms individually applied to each local view. Defaults to :code:`[]`.
        generator: Numpy generator used for random number generation. Defaults to :code:`None`, in which case the
            default numpy generator will be used.
        cache_dir: Directory in which the view files will be saved in case :code:`write_views` is set to :code:`True`.
            Defaults to :code:`None`.
        write_views: Boolean indicating whether or not to cache view files for inspection. Defaults to :code:`False`.
    
    Attributes:
        num_global_views: Number of global views to generate. 
        num_local_views: Number of local views to generate.
        global_scale_interval: Interval the scale factors for global view radii are drawn out of.
        local_scale_interval: Interval the scale factors for local view radii are drawn out of.

    Raises:
        ValueError:
            | If :code:`num_global_dimensions` or :code:`num_local_dimensions` is larger than `3`.
            | If :code:`num_global_dimensions` or :code:`num_local_dimensions` is less than `1`.
            | If :code:`num_global_views` is less than `1`, since a principal view has to be generated.
            | If :code:`num_local_views` is less than `0`.
            | If :code:`cutoff_intervals` contains a key that is not an existing column.
            | If :code:`cache_dir` is :code:`None` while :code:`write_views` is :code:`True`.
    """

    def __init__(  # pylint: disable=too-many-arguments, too-many-locals
        self,
        base_tile_radius: float,
        *,
        num_global_views: int = 2,
        num_local_views: int = 4,
        num_global_dimensions: int = 2,
        num_local_dimensions: int = 3,
        p_norm: Union[int, float] = np.inf,
        global_scale_interval: Tuple[float, float] = (1.2, 1.5),
        local_scale_interval: Tuple[float, float] = (0.5, 0.8),
        cutoff_intervals: Optional[Dict[str, Tuple[float, float]]] = None,
        columns: Optional[List[str]] = None,
        universal_transforms: Optional[List[Callable[[PointCloud], PointCloud]]] = None,
        global_transforms: Optional[List[Callable[[PointCloud], PointCloud]]] = None,
        local_transforms: Optional[List[Callable[[PointCloud], PointCloud]]] = None,
        generator: Optional[np.random.Generator] = None,
        cache_dir: Optional[str] = None,
        write_views: bool = False,
    ) -> None:
        self.num_global_views = num_global_views
        self.num_local_views = num_local_views
        self._num_global_dimensions = num_global_dimensions
        self._num_local_dimensions = num_local_dimensions
        self._base_tile_radius = base_tile_radius
        self._p_norm = p_norm
        self.global_scale_interval = global_scale_interval
        self.local_scale_interval = local_scale_interval

        self._cutoff_intervals = cutoff_intervals or {}
        self._columns = columns or ["x", "y", "z"]

        self._universal_transforms = universal_transforms or []
        self._global_transforms = global_transforms or []
        self._local_transforms = local_transforms or []

        self._generator = generator or np.random.default_rng()

        if write_views and cache_dir is None:
            raise ValueError("write_views is active but cache directory is None.")

        self._cache_dir = cache_dir
        self._write_views_ = write_views

        if num_global_dimensions > 3 or num_local_dimensions > 3:
            raise ValueError("Maximum number of dimensions is 3.")

        if num_global_dimensions < 1 or num_local_dimensions < 1:
            raise ValueError("Cannot operate on less than one dimension.")

        if num_global_views < 1:
            raise ValueError("Must generate at least one principal view.")

        if num_local_views < 0:
            raise ValueError("Cannot generate a negative number of views.")

    def get_maximum_scale(self) -> float:
        """
        Returns the maximum scale factor that the :code:`base_tile_radius` may be multiplied with.
        """

        return max(self.global_scale_interval[1], self.local_scale_interval[1])

    def _generate_cutoff_mask(self, point_cloud: PointCloud) -> npt.NDArray:
        """
        Generates a mask for cutting off points outside the area specified by the cutoff intervals.

        Args:
            point_cloud: Point cloud the cutoff mask should be generated for.

        Returns:
            Boolean mask set to :code:`True` on indices of points that are contained in the percentuals specified in
            :code:`cutoff_intervals`.
        """

        if not self._cutoff_intervals:
            cutoff_mask = np.ones(len(point_cloud), dtype=bool)
            return cutoff_mask

        cutoff_conditions = []

        for key in self._cutoff_intervals.keys():

            if key not in self._columns:
                raise ValueError("Cannot set a cutoff on a non-existant column.")

            min_value = point_cloud[key].min()
            max_value = point_cloud[key].max()

            value_range = max_value - min_value
            cutoff_interval = self._cutoff_intervals[key]

            cutoff_low = min_value + cutoff_interval[0] * value_range
            cutoff_high = min_value + cutoff_interval[1] * value_range

            cutoff_conditions.append(point_cloud[key] >= cutoff_low)
            cutoff_conditions.append(point_cloud[key] <= cutoff_high)

        cutoff_mask = np.logical_and.reduce(cutoff_conditions)

        return cutoff_mask

    def _get_view(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        point_cloud: PointCloud,
        original_point_cloud: PointCloud,
        center_point: npt.NDArray,
        is_global: bool = False,
        radius: Optional[float] = None,
    ) -> Tuple[PointCloud, List[int]]:
        """
        Generates a global or local view from the given points within a given radius around the center point. If no
        radius is given, one will be randomly generated.

        Args:
            point_cloud: Point cloud to generate the view from.
            original_point_cloud: The point cloud before any kind of augmentation was applied.
            center_point: Center point of the view.
            is_global: Whether to generate a global or local view. Defaults to :code:`False`.
            radius: Radius of the view. Defaults to :code:`None`, in which case a radius will be randomly generated
                using the according scale intervals and the :code:`base_tile_radius`.

        Returns:
            view: Point cloud containing the coordinates and original coordinates of all points
                within the view.
            indices_in_view: Indices of all points in :code:`view`.

        Shape:
            - :code:`point_cloud`: :math:`(N, D)`
            - :code:`original_point_cloud`: :math:`(N, D)`
            - :code:`center_point`: :math:`(D)`
            - Output:
                - :code:`view`: :math:`N'`
                - :code:`indices_in_view`: :math:`N'`

            | where
            |
            | :math:`N` = number of input points
            | :math:`N'` = number of points in the view
            | :math:`D` = number of feature channels
        """

        if radius is None:
            scale_interval = self.global_scale_interval if is_global else self.local_scale_interval
            scale = self._generator.uniform(scale_interval[0], scale_interval[1])
            radius = scale * self._base_tile_radius

        num_dimensions = self._num_global_dimensions if is_global else self._num_local_dimensions

        adjusted_point_coordinates = point_cloud.iloc[:, :num_dimensions]
        adjusted_center_point = center_point[:num_dimensions]
        kd_tree = KDTree(adjusted_point_coordinates)
        indices_in_view = kd_tree.query_ball_point(adjusted_center_point, radius, p=self._p_norm)

        points_in_view = point_cloud.iloc[indices_in_view]  # type: ignore[index]
        originial_points_in_view = original_point_cloud.iloc[indices_in_view]  # type: ignore[index]

        original_columns = [f"{column}_original" for column in self._columns]
        view_columns = self._columns + original_columns

        view_dataframe = pandas.DataFrame(columns=view_columns)
        view_dataframe[self._columns] = points_in_view
        view_dataframe[original_columns] = originial_points_in_view

        view = PointCloud(view_dataframe)
        return view, indices_in_view  # type: ignore[return-value]

    def __generate_global_views(
        self, point_cloud: PointCloud, original_point_cloud: PointCloud, principal_view: PointCloud
    ) -> List[PointCloud]:
        """
        Generates global views from a given point cloud. The center points of the views are restricted to be contained
        in the given principal view.

        Args:
            point_cloud: Point cloud to generate global views from.
            original_point_cloud: The Point cloud before any kind of augmentation was applied.
            principal_view: Point cloud representing the principal view.

        Returns:
            List containing the appropriate number of global views stored in point cloud objects.

        Shape:
            - :code:`point_cloud`: :math:`(N, D)`
            - :code:`original_point_cloud`: :math:`(N, D)`
            - Output: List of length :math:`G` where each element is a point cloud of size :math:`N_{gi}`

            | where
            |
            | :math:`N` = number of points
            | :math:`N_{gi}` = number of points in the i-th global view
            | :math:`D` = number of feature channels
            | :math:`G` = number of global views
        """
        principal_view_xyz = principal_view.xyz()

        global_views = []

        for _ in range(self.num_global_views - 1):
            global_center_point = self._generator.choice(principal_view_xyz)

            global_view, _ = self._get_view(point_cloud, original_point_cloud, global_center_point, is_global=True)
            global_views.append(global_view)

        return global_views

    def _generate_local_views(
        self,
        point_cloud: PointCloud,
        original_point_cloud: PointCloud,
        principal_view: PointCloud,
        indices_in_principal_view: List[int],
    ) -> List[PointCloud]:
        """
        Generates local views from a given point cloud. The center points of the views are restricted to be contained in
        the given principal view. Tries to minimize overlapping of the local views.

        Args:
            point_cloud: Point cloud to generate local views from. The first three columns are expected to represent the
                xyz-coordinates of the points.
            original_point_cloud: The Point cloud before any kind of augmentation was applied. The first three columns
                are expected to represent the xyz-coordinates of the points.
            principal_view: Point cloud representing the principal view.
            indices_in_principal_view: Indices of all points in the principal view.

        Returns:
            List containing the appropriate number of local views.

        Shape:
            - :code:`point_cloud`: :math:`(N, D)`
            - :code:`original_point_cloud`: :math:`(N, D)`
            - :code:`indices_in_principal_view`: :math:`(N)`
            - Output: List of length :math:`L` where each element is a point cloud of size :math:`N_{li}`

            | where
            |
            | :math:`N` = number of points
            | :math:`N_{li}` = number of points in the i-th local view
            | :math:`D` = number of feature channels
            | :math:`L` = number of local views
        """

        # mask used to create appropriate spacing between centers of local views
        covered_by_local_views_mask = np.zeros_like(principal_view, dtype=bool)
        principal_view_xyz = principal_view.xyz()
        local_views = []

        for _ in range(self.num_local_views):

            if covered_by_local_views_mask.all():
                # all points already covered by local views, reset mask
                covered_by_local_views_mask[:] = False

            local_center_index = self._generator.choice(np.where(~covered_by_local_views_mask)[0])
            local_center_point = principal_view_xyz[local_center_index]

            local_view, indices_in_local_view = self._get_view(
                point_cloud, original_point_cloud, local_center_point, is_global=False
            )
            local_views.append(local_view)

            covered_by_local_views_mask[np.isin(indices_in_principal_view, indices_in_local_view)] = True

        return local_views

    def _apply_transforms(
        self, point_cloud: PointCloud, transforms: List[Callable[[PointCloud], PointCloud]]
    ) -> PointCloud:
        """
        Applies a list of transforms to a given point cloud.

        Args:
            point_cloud: The point cloud to transform.
            transforms: Transforms that will be applied to :code:`point_cloud`

        Returns:
            The transformed point cloud.
        """

        for transform in transforms:
            point_cloud = transform(point_cloud)

        return point_cloud

    def _write_views(self, global_views: List[PointCloud], local_views: List[PointCloud]) -> None:
        """
        Writes the views as `.ply` files to the specified cache directory for inspection.

        Args:
            global_views: List of global views.
            local_views: List of local views.
        """

        cache_path = Path(self._cache_dir)  # type: ignore[arg-type]

        for i, global_view in enumerate(global_views):
            file_name = f"global_view_{i}.ply"
            file_path = cache_path / file_name

            global_view.to(file_path)

        for i, local_view in enumerate(local_views):
            file_name = f"local_view_{i}.ply"
            file_path = cache_path / file_name

            local_view.to(file_path)

    def __call__(
        self,
        point_cloud: PointCloud,
        *,
        principal_center_point: Optional[npt.NDArray] = None,
        principal_view_radius: Optional[float] = None,
    ) -> Tuple[List[PointCloud], List[PointCloud]]:
        """
        Implements the view generation process. First generates a principal view. From there, the appropriate number of
        local and global views are generated. The specified transforms are applied to each view.

        Args:
            point_cloud: Point cloud to generate views from.
            principal_center_point: Center point of the principal view. Defaults to :code:`None`, in which case one is
                sampled from the point cloud.
            principal_view_radius: Radius of the principal view. Defaults to :code:`None`, in which case one is randomly
                generated based on the :code:`global_scale_interval` and the :code:`base_tile_radius`.

        Returns: A tuple with the following elements:
            :code:`global_views`: List of all generated global views, with the principal view being at position `0`.
            :code:`local_views`: List of all generated local views.

        Shape:
            - :code:`principal_center_point`: :math:`(D)`
            - Output:
                - :code:`global_views`: List of length :`G` where each element is a point cloud of size :math:`N_{gi}`
                - :code:`local_views`: List of length :`L` where each element is a point cloud of size :math:`N_{li}`

            | where
            |
            | :math:`D` = number of coordinate dimensions
            | :math:`G` = number of global views
            | :math:`L` = number of local views
            | :math:`N_{li}` = number of points in the i-th local view
            | :math:`N_{gi}` = number of points in the i-th global view
        """
        augmented_point_cloud = self._apply_transforms(point_cloud, self._universal_transforms)

        if principal_center_point is None:
            cutoff_mask = self._generate_cutoff_mask(point_cloud)
            original_points = point_cloud[self._columns].to_numpy()

            principal_center_index = self._generator.choice(np.where(cutoff_mask)[0])
            principal_center_point = original_points[principal_center_index]

        principal_view, indices_in_principal_view = self._get_view(
            augmented_point_cloud,
            point_cloud,
            principal_center_point,
            is_global=True,
            radius=principal_view_radius,
        )

        global_views = [principal_view]
        global_views.extend(self.__generate_global_views(augmented_point_cloud, point_cloud, principal_view))
        local_views = self._generate_local_views(point_cloud, point_cloud, principal_view, indices_in_principal_view)

        for global_view in global_views:
            self._apply_transforms(global_view, self._global_transforms)

        for local_view in local_views:
            self._apply_transforms(local_view, self._local_transforms)

        if self._write_views_:
            self._write_views(global_views, local_views)

        return global_views, local_views
