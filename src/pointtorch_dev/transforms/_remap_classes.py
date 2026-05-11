"""Remapping of heterogenous semantic segmentation labels."""

__all__ = ["RemapClasses"]

from typing import cast, Dict, List, Optional, Set, Union

import numpy as np
import numpy.typing as npt
import torch
from torch_scatter import scatter_sum


class RemapClasses(torch.nn.Module):
    """
    Remaps potentially heterogenous semantic segmentation labels to a target set of labels.
    The transform assumes that input labels are already valid for their source labeling type: each label must either be
    :code:`unlabeled_class_id` or a non-negative source class ID in the range defined by the corresponding
    class-to-ID mapping.

    Args:
        full_class_to_id: Mapping of class names to class IDs for the most detailed set of labels.
        classes_to_aggregate: Aggregation of classes in the target set of labels that should be output by this
            transform. The class aggregation is represented as a dictionary that maps the names of the aggregated target
            classes to lists of the original, detailed class names as defined in :code:`full_class_to_id`. If set to
            :code:`None`, the classes defined by :code:`full_class_to_id` are used as the target classes.
        class_aggregation_per_labeling_type: Mapping of labeling type IDs to the corresponding class aggregation. Each
            class aggregation is represented as a dictionary that maps the names of the aggregated classes to lists
            of the original, detailed class names. Defaults to :code:`None`. Must be provided if the labels are
            heterogenous.
        class_to_id_per_labeling_type: Mapping of labeling type IDs to the corresponding mapping from class names to
            numeric class IDs. Defaults to :code:`None`. Must be provided if the labels are heterogenous.
        unlabeled_class_id: Special semantic class ID that should be assigned to points whose labels cannot be remapped.
            Must be a negative number. Defaults to :code:`-1`.

    Raises:
        ValueError: If :code:`class_aggregation_per_labeling_type` is :code:`None` but
            :code:`class_to_id_per_labeling_type` is provided, or vice-versa.
        ValueError: If :code:`class_aggregation_per_labeling_type` and :code:`class_to_id_per_labeling_type` contain
            different keys.
        ValueError: If :code:`classes_to_aggregate` or :code:`class_aggregation_per_labeling_type` contain invalid
            or duplicate class names with respect to :code:`full_class_to_id`.
        ValueError: If :code:`class_to_id_per_labeling_type` contains invalid class names, non-integer class IDs,
            negative class IDs, duplicate class IDs, or non-consecutive class IDs.
        ValueError: If :code:`classes_to_aggregate` is incomplete and therefore does not cover all classes defined by
            :code:`full_class_to_id`.
    """

    def __init__(
        self,
        full_class_to_id: Dict[str, int],
        *,
        classes_to_aggregate: Optional[Dict[str, List[str]]] = None,
        class_aggregation_per_labeling_type: Optional[Dict[str, Dict[str, List[str]]]] = None,
        class_to_id_per_labeling_type: Optional[Dict[str, Dict[str, int]]] = None,
        unlabeled_class_id: int = -1,
    ):
        super().__init__()

        if unlabeled_class_id >= 0:
            raise ValueError("Invalid class ID must be a negative number.")

        if (class_aggregation_per_labeling_type is not None) != (class_to_id_per_labeling_type is not None):
            raise ValueError(
                "Both or none of class_aggregation_per_labeling_type and class_to_id_per_labeling_type must be "
                + "specified."
            )

        if (
            (class_aggregation_per_labeling_type is not None)
            and (class_to_id_per_labeling_type is not None)
            and set(class_aggregation_per_labeling_type.keys()) != set(class_to_id_per_labeling_type.keys())
        ):
            raise ValueError(
                "class_aggregation_per_labeling_type and class_to_id_per_labeling_type must contain the same keys."
            )

        self.validate_class_to_id_mapping("class_to_id", full_class_to_id, list(full_class_to_id.keys()))

        if classes_to_aggregate is not None:
            self.validate_class_aggregation(full_class_to_id, "classes_to_aggregate", classes_to_aggregate)

        if class_aggregation_per_labeling_type is not None:
            for labeling_type, class_aggregation in class_aggregation_per_labeling_type.items():
                self.validate_class_aggregation(
                    full_class_to_id, f"class_aggregation_per_labeling_type[{labeling_type}]", class_aggregation
                )
        if class_to_id_per_labeling_type is not None:
            for labeling_type, local_class_to_id in class_to_id_per_labeling_type.items():
                self.validate_class_to_id_mapping(
                    f"class_to_id_per_labeling_type[{labeling_type}]",
                    local_class_to_id,
                    list(
                        cast(Dict[str, Dict[str, List[str]]], class_aggregation_per_labeling_type)[labeling_type].keys()
                    ),
                )

        self._full_class_to_id = full_class_to_id
        self._class_aggregation_per_labeling_type = class_aggregation_per_labeling_type
        self._class_to_id_per_labeling_type = class_to_id_per_labeling_type

        if classes_to_aggregate is not None:
            self._classes_to_aggregate = classes_to_aggregate
        else:
            self._classes_to_aggregate = {class_name: [class_name] for class_name in full_class_to_id}
        self._unlabeled_class_id = unlabeled_class_id

        self._compute_and_register_class_remappings()

    @staticmethod
    def validate_class_aggregation(
        class_to_id: Dict[str, int], param_name: str, class_aggregation: Dict[str, List[str]]
    ) -> None:
        """
        Checks that a class aggregation mapping contains each original class name at most once and only contains valid
        original class names.

        Args:
            class_to_id: Mapping of original class names to class IDs.
            param_name: Name of the class mapping to check.
            class_aggregation: Class aggregation mapping dictionary to check.

        Raises:
            ValueError: If the class mapping contains invalid or duplicate class names.
        """

        valid_class_names = set(class_to_id.keys())
        invalid_class_names = set()
        seen_class_names: Set[str] = set()
        duplicate_class_names = set()

        for class_names in class_aggregation.values():
            class_names_set = set(class_names)
            invalid_class_names.update(class_names_set.difference(valid_class_names))
            duplicate_class_names.update(class_names_set.intersection(seen_class_names))
            duplicate_class_names.update(
                class_name for class_name in class_names_set if class_names.count(class_name) > 1
            )
            seen_class_names.update(class_names_set)

        if len(invalid_class_names) > 0:
            raise ValueError(f"{param_name} contains invalid class names: {invalid_class_names}.")
        if len(duplicate_class_names) > 0:
            raise ValueError(f"{param_name} contains duplicate class names: {duplicate_class_names}.")

    @staticmethod
    def validate_class_to_id_mapping(
        param_name: str, class_to_id_mapping: Dict[str, int], valid_class_names: List[str]
    ) -> None:
        """
        Checks that a class-to-ID mapping uses unique, non-negative, consecutive integer IDs and contains
        only valid class names.

        Args:
            param_name: Name of the mapping to check.
            class_to_id_mapping: Mapping dictionary to check.

        Raises:
            ValueError: If the mapping contains invalid or duplicate class IDs or invalid class names.
        """

        class_ids = list(class_to_id_mapping.values())

        invalid_class_names = set(class_to_id_mapping.keys()).difference(valid_class_names)

        if len(invalid_class_names):
            raise ValueError(f"{param_name} contains invalid class names: {invalid_class_names}.")

        if any(not isinstance(class_id, int) for class_id in class_ids):
            raise ValueError(f"{param_name} must contain integer class IDs.")

        if any(class_id < 0 for class_id in class_ids):
            raise ValueError(f"{param_name} must contain only non-negative class IDs.")

        if len(set(class_ids)) != len(class_ids):
            raise ValueError(f"{param_name} contains duplicate class IDs.")

        if class_ids and set(class_ids) != set(range(len(class_ids))):
            raise ValueError(f"{param_name} must contain consecutive class IDs starting at 0.")

    def _compute_and_register_class_remappings(self) -> None:
        """
        Computes the class remapping tensors for each labeling type and registers them as buffers.

        Raises:
            ValueError: If the class aggregation defined by :code:`target_class_aggregation` (constructor argument) is
                incomplete.
        """

        if self._class_to_id_per_labeling_type is not None:
            labeling_types = set(self._class_to_id_per_labeling_type)
        else:
            labeling_types = {"full"}

        for labeling_type in labeling_types:
            if labeling_type == "full":
                src_class_to_id = self._full_class_to_id
                src_class_aggregation = {class_name: [class_name] for class_name in self._full_class_to_id}
            else:
                src_class_to_id = cast(Dict[str, Dict[str, int]], self._class_to_id_per_labeling_type)[labeling_type]
                src_class_aggregation = cast(
                    Dict[str, Dict[str, List[str]]], self._class_aggregation_per_labeling_type
                )[labeling_type]

            class_remapping = torch.full(
                (len(src_class_to_id),), dtype=torch.long, fill_value=cast(int, self._unlabeled_class_id)
            )
            for src_class_name, src_subclasses in src_class_aggregation.items():
                for target_class_id, target_subclasses in enumerate(self._classes_to_aggregate.values()):
                    if set(src_subclasses).issubset(set(target_subclasses)):
                        src_id = src_class_to_id[src_class_name]
                        class_remapping[src_id] = target_class_id
                        break

            if labeling_type == "full" and (class_remapping == self._unlabeled_class_id).any():
                missing_classes = []
                for class_name, class_id in self._full_class_to_id.items():
                    if class_remapping[class_id] == self._unlabeled_class_id:
                        missing_classes.append(class_name)
                raise ValueError(
                    f"Class aggregation is incomplete and does not include the following classes: {missing_classes}."
                )

            self.register_buffer(f"_class_remapping_{labeling_type}", class_remapping)

        self._id_to_class: Dict[int, str] = {}
        for target_class_id, target_class_name in enumerate(self._classes_to_aggregate):
            self._id_to_class[target_class_id] = target_class_name

    def id_to_class(self) -> Dict[int, str]:
        """
        Returns:
            Mapping of target class IDs to target class names. The returned mapping corresponds to the target label
            space defined by :code:`classes_to_aggregate`, or to the full label space if no aggregation was specified.
        """
        id_to_class: Dict[int, str] = {}
        for target_class_id, target_class_name in enumerate(self._classes_to_aggregate):
            id_to_class[target_class_id] = target_class_name
        return id_to_class

    def class_to_id(self) -> Dict[str, int]:
        """
        Returns:
            Mapping of target class names to target class IDs. This is the inverse mapping of :code:`id_to_class` for
            the target label space represented by this transform.
        """
        return {class_name: class_id for class_id, class_name in self.id_to_class().items()}

    def aggregate_class_distributions(
        self,
        class_distribution_per_labeling_type: Dict[str, npt.NDArray],
        allow_partial_labels: bool = True,
    ) -> npt.NDArray:
        """
        Aggregates class distributions from one or more labeling types into the target label space of this transform.

        For each labeling type, the class counts are remapped according to the corresponding class remapping defined by
        this transform. Classes that cannot be mapped to the target label space are ignored. If
        :code:`allow_partial_labels` is :code:`False`, labeling types whose remapping would leave any class unmapped
        are skipped entirely.

        Args:
            class_distribution_per_labeling_type: Mapping of labeling type IDs to arrays containing the number of
                points for each class in the respective labeling type.
            allow_partial_labels: Whether class distributions of labeling types with only partially compatible labels
                should contribute their compatible classes. If :code:`False`, only fully compatible labeling types are
                used. Defaults to :code:`True`.

        Returns:
            Array containing the aggregated number of points for each target class in the target label space.

        Raises:
            ValueError: If the provided class distributions are not consistent with the supported labeling types or if
                the number of classes in a class distribution is inconsistent with the corresponding class-to-ID
                mapping.

        Shape:
            - | :code:`class_distribution_per_labeling_type[labeling_type]`: :math:`(C_l)`
            - | Output: :math:`(C_t)`
              |
              | where
              |
              | :math:`C_l` = number of classes for a given labeling type
              | :math:`C_t` = number of target classes
        """

        aggregated_class_distribution = np.zeros(len(self._classes_to_aggregate), dtype=np.float64)

        labeling_types = set(class_distribution_per_labeling_type.keys())

        if self._class_to_id_per_labeling_type is not None:
            valid_labeling_types = set(self._class_to_id_per_labeling_type)
            class_to_id_per_labeling_type = self._class_to_id_per_labeling_type
        else:
            valid_labeling_types = {"full"}
            class_to_id_per_labeling_type = {"full": self._full_class_to_id}

        invalid_labeling_types = labeling_types.difference(valid_labeling_types)

        if len(invalid_labeling_types) > 0:
            raise ValueError(f"The class distribution contains invalid labeling type IDs: {invalid_labeling_types}.")

        for labeling_type in labeling_types:
            if len(class_distribution_per_labeling_type[labeling_type]) != len(
                class_to_id_per_labeling_type[labeling_type]
            ):
                raise ValueError(
                    f"The number of classes in the class distribution for {labeling_type} is not consistent with the "
                    + "class to ID mapping"
                )

        for labeling_type in labeling_types:
            local_class_distribution = class_distribution_per_labeling_type[labeling_type]

            class_remapping = getattr(self, f"_class_remapping_{labeling_type}")

            if not allow_partial_labels and (class_remapping == self._unlabeled_class_id).any():
                continue

            remap_mask = class_remapping != self._unlabeled_class_id
            local_class_distribution = cast(npt.NDArray, local_class_distribution)

            aggregated_class_distribution += scatter_sum(
                torch.from_numpy(local_class_distribution)[remap_mask],
                class_remapping[remap_mask],
                dim=-1,
                dim_size=len(aggregated_class_distribution),
            ).numpy()

        return aggregated_class_distribution

    def forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        labels: Union[npt.NDArray, torch.Tensor],
        labeling_types: Optional[Union[str, List[str]]] = None,
        batch_indices: Optional[Union[npt.NDArray, torch.Tensor]] = None,
        allow_partial_labels: bool = True,
    ) -> Union[npt.NDArray, torch.Tensor]:
        r"""
        Remaps labels with potentially heterogeneous semantics to the target set of labels represented by this
        transform. Labels that cannot be remapped are set to :code:`self._unlabeled_class_id`.

        If :code:`labeling_types` is :code:`None`, the labels are assumed to already use the full label space defined
        by :code:`full_class_to_id`. Otherwise, :code:`labeling_types` determines which source label space applies
        either to the whole input or to each batch item.

        Args:
            labels: Label array or tensor to remap. Labels must either be :code:`unlabeled_class_id` or valid,
                non-negative source class IDs for the selected labeling type.
            labeling_types: Labeling type or labeling types of the input labels. Can be either a single string if all
                labels use the same source labeling type, a list of strings with one entry per batch item, or
                :code:`None` to use the full-label remapping.
            batch_indices: Batch-item indices assigning each entry in :code:`labels` to a batch item. May be given as
                a numpy array or torch tensor. Must not be :code:`None` if :code:`labeling_types` is a list.
            allow_partial_labels: Whether the labels of datasets for which only some classes are compatible with the
                target label space should contribute their compatible classes. If :code:`False`, labels of incompatible
                labeling types are entirely mapped to :code:`self._unlabeled_class_id`. Defaults to :code:`True`.

        Returns:
            Remapped labels in the same container type as the input :code:`labels`.

        Raises:
            ValueError: If :code:`labeling_types` is :code:`None` while heterogeneous labels are configured.
            ValueError: If :code:`labeling_types` contains invalid labeling type IDs.
            ValueError: If :code:`labeling_types` is a list but :code:`batch_indices` is :code:`None`.

        Shape:
            - | :code:`labels`: :math:`(N)`
            - | :code:`batch_indices`: :math:`(N)`
            - | :code:`labeling_types`: :math:`(B)`
            - | Output: :math:`(N)`.
              |
              | where
              |
              | :math:`N` = number of points
              | :math:`B` = batch size
        """

        if self._class_aggregation_per_labeling_type is not None and labeling_types is None:
            raise ValueError("Labeling types must be provided when using heterogenous labels.")

        return_numpy = False

        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)
            return_numpy = True
        if isinstance(batch_indices, np.ndarray):
            batch_indices = torch.from_numpy(batch_indices)

        device = labels.device
        remapped_labels = torch.full_like(labels, fill_value=cast(int, self._unlabeled_class_id))

        if labeling_types is not None:
            if isinstance(labeling_types, str):
                labeling_types = [labeling_types]
            elif batch_indices is None:
                raise ValueError("Batch indices must be provided when labeling types is a list.")

            if self._class_to_id_per_labeling_type is not None:
                valid_labeling_types = set(self._class_to_id_per_labeling_type)
            else:
                valid_labeling_types = {"full"}

            invalid_labeling_types = set(labeling_types).difference(valid_labeling_types)

            if len(invalid_labeling_types) > 0:
                raise ValueError(f"Invalid labeling type IDs were provided: {invalid_labeling_types}.")

            labeling_types_np = np.array(labeling_types, dtype=str)

            for labeling_type in np.unique(labeling_types_np):
                batch_item_mask: Optional[Union[slice, torch.Tensor]]
                if batch_indices is not None:
                    selected_batch_indices = (
                        torch.from_numpy(np.flatnonzero(labeling_types_np == labeling_type)).to(device).long()
                    )
                    batch_item_mask = torch.nonzero(torch.isin(batch_indices, selected_batch_indices), as_tuple=False)
                else:
                    batch_item_mask = None

                class_remapping = getattr(self, f"_class_remapping_{labeling_type}")

                if not allow_partial_labels and (class_remapping == self._unlabeled_class_id).any():
                    if batch_item_mask is None:
                        batch_item_mask = slice(None)
                    remapped_labels[batch_item_mask] = self._unlabeled_class_id
                else:
                    if batch_item_mask is None:
                        selected_labels = labels
                        valid_mask = selected_labels != self._unlabeled_class_id
                        valid_batch_item_mask = valid_mask
                        invalid_batch_item_mask = ~valid_mask
                    else:
                        selected_labels = labels[batch_item_mask]
                        valid_mask = selected_labels != self._unlabeled_class_id
                        valid_batch_item_mask = cast(torch.Tensor, batch_item_mask)[valid_mask]
                        invalid_batch_item_mask = cast(torch.Tensor, batch_item_mask)[~valid_mask]

                    remapped_labels[valid_batch_item_mask] = class_remapping[selected_labels[valid_mask]]
                    remapped_labels[invalid_batch_item_mask] = self._unlabeled_class_id
        else:
            valid_mask = torch.nonzero(labels != self._unlabeled_class_id, as_tuple=False).flatten()
            remapped_labels = labels.clone()
            remapped_labels[valid_mask] = cast(torch.Tensor, self._class_remapping_full)[labels[valid_mask]]

        if return_numpy:
            return remapped_labels.cpu().numpy()

        return remapped_labels
