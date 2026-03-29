"""Serialized attention module of the PointTransformerV3 architecture."""

__all__ = ["RelativePositionalEncoding", "SerializedAttention"]

from typing import Optional, Tuple, cast

from pointtorch.config import flash_attention_is_available
import torch
from torch import nn


class RelativePositionalEncoding(torch.nn.Module):
    r"""
    Relative positional encoding (RPE) module of the PointTransformerV3 (PTV3). By default, the PTV3 uses
    flash attention with enhanced conditional positional encoding (xCPE) instead of RPE. This module is only used as a
    fallback when the flash attention package is not available.

    Args:
        patch_size: The number of neighboring points considered together for the attention mechanism.
        num_heads: The number of attention heads used.
    """

    def __init__(self, patch_size: int, num_heads: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        # it is unclear why these numbers were chosen
        self.pos_boundaries = int((4 * patch_size) ** (1 / 3) * 2)
        self.rpe_num = 2 * self.pos_boundaries + 1
        self.rpe_table = torch.nn.Parameter(torch.zeros(3 * self.rpe_num, num_heads))
        torch.nn.init.trunc_normal_(self.rpe_table, std=0.02)

    def forward(self, relative_positions: torch.Tensor) -> torch.Tensor:
        r"""
        Forward pass of the Relative Positional Encoding module.

        Args:
            relative_positions: Tensor that, for each patch and for each voxel in that patch, contains the positions
                of all voxels in the patch relative to that voxel.

        Returns:
            Relative positional encoding.

        Shape:
            - :code:`relative_positions`: :math:`(P, K, K, 3)`
            - Output: :math:`(P, H, K, K)`

            | where
            |
            | :math:`P = \text{ number of patches}`
            | :math:`H = \text{ number of attention heads}`
            | :math:`K = \text{ patch size}`
        """
        index = (
            relative_positions.clamp(-self.pos_boundaries, self.pos_boundaries)  # clamp into bnd
            + self.pos_boundaries  # relative position to positive index
            + torch.arange(3, device=relative_positions.device) * self.rpe_num  # x, y, z stride
        )  # shape (P, K, K, 3)
        out = self.rpe_table.index_select(0, index.reshape(-1))
        out = out.view(index.shape + (-1,)).sum(3)  # (P, K, K, H)
        out = out.permute(0, 3, 1, 2)  # (P, K, K, H) -> (P, H, K, K)
        return out


class SerializedAttention(nn.Module):  # pylint: disable=too-many-instance-attributes
    r"""
    Serialized attention module of the PointTransformerV3. It applies patch attention to serialized point clouds:
    voxels are grouped along an 1D serialization order into non-overlapping patches and attention is performed within
    each patch. To increase the interaction of points across these patches, different curves are used to serialize the
    point cloud. By default, the permutation of these orders is randomly shuffled to prevent limiting the receptive
    field of each attention layer to single pattern.
    By default, this module relies on flash attention and does not include a form of positional encoding. Instead, the
    serialized blocks calling this module include enhanced conditional positional encoding (xCPE). If the flash
    attention package is not available, this module provides a fallback attention mechanism that uses relative
    positional encoding (RPE).

    Unlike the default variant with flash attention, the fallback implementation using RPE requires all point clouds to
    have least at as many voxels as the patch size. In the original implementation, this was achieved by reducing the
    patch size to the smallest point cloud size. This solution has two problems: it changes the set of points that are
    within the same cluster even for larger point clouds, which further increases the difference to the flash
    attention-based implementation, and it crashes for specific inputs. To solve these problems, the fallback
    implementation was changed: the intended patch size is always used and smaller point clouds are instead padded to be
    at least the size of a full patch.

    Args:
        feature_dim: The number of input and output feature channels.
        num_heads: The number of attention heads used.
        patch_size: The number of neighboring points considered together for the attention mechanism.
        qkv_bias: Whether to use biases in the linear layers of the serialized attention that compute the attention
            query, key, and value. Defaults to `True`.
        qk_scale: Factor to scale the query and key tensor by during the self attention mechanism. See `Ashish \
            Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia \
            Polosukhin. "Attention Is All You Need." 31st Conference on Neural Information Processing Systems \
            (NIPS 2017). <https://doi.org/10.48550/arXiv.1706.03762>`__ for an explanation of scaled dot-product
            attention. If set to :code:`None`, the default scaling factor for scaled dot-product attention is used.
            Defaults to :code:`None`.
        p_dropout_attention: Dropout probability for the attention layers. Defaults to 0.
        p_dropout_projection: Dropout probability for the feature projection layers. Defaults to 0.
        order_index: Index of the serialization oder to be used in the list of serialization orders. Defaults to 0.
        enable_rpe: Whether to use relative positional encoding (RPE). When flash attention is used, RPE is not used
            and the enhanced conditional positional encoding (xCPE) in the :code:`SerializedBlock` is the only form 
            of positional encoding used. Therefore, this parameter has to be set to :code:`False` when 
            flash attention is used. Defaults to :code:`False`.
        enable_flash: Whether to use flash attention. It is recommended to use flash attention when using serialized
            attention, but in case flash attention is not installed, this option allows disabling it. Defaults to
            :code:`True`.
        upcast_attention: Whether to upcast the query and key tensors to 32-bit float precision before computing the
            attention. Since flash attention only works with 16-bit float precision, this has to be set to :code:`False`
            when flash attention is used. Defaults to :code:`False`.
        upcast_softmax: Whether to upcast the attention tensor to 32-bit float precision before applying the
            softmax function to it. Since flash attention only works with 16-bit float precision, this has to be set to
            :code:`False` when flash attention is used. Defaults to :code:`False`.

    Raises:
        ValueError: If :code:`num_heads` is not a divider of :code:`feature_dim`.
        ValueError: If :code:`enable_flash` is set to :code:`True` and the flash attention package is not installed.
        ValueError: If :code:`enable_rpe` is :math:`True` while using flash attention.
        ValueError: If :code:`upcast_attention` is :math:`True` while using flash attention.
        ValueError: If :code:`upcast_softmax` is :math:`True` while using flash attention.
    """

    def __init__(
        self,
        feature_dim: int,
        num_heads: int,
        patch_size: int,
        *,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        p_dropout_attention: float = 0.0,
        p_dropout_projection: float = 0.0,
        order_index: int = 0,
        enable_rpe: bool = False,
        enable_flash: bool = True,
        upcast_attention: bool = False,
        upcast_softmax: bool = False,
    ) -> None:
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("The feature dimension must be divisible by the number of heads.")
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.scale = (feature_dim // num_heads) ** -0.5 if qk_scale is None else qk_scale
        self.order_index = order_index
        self.upcast_attention = upcast_attention
        self.upcast_softmax = upcast_softmax
        self.enable_rpe = enable_rpe
        self.enable_flash = enable_flash
        if enable_flash:
            if not flash_attention_is_available():
                raise ValueError("Flash attention has to be installed to be used.")
            if enable_rpe:
                raise ValueError("Set enable_rpe to False when using Flash Attention.")
            if upcast_attention:
                raise ValueError("Set upcast_attention to False when using Flash Attention.")
            if upcast_softmax:
                raise ValueError("Set upcast_softmax to False when using Flash Attention.")
            self.p_dropout_attention = p_dropout_attention
        else:
            self.attention_dropout = torch.nn.Dropout(p_dropout_attention)

        self.qkv = torch.nn.Linear(feature_dim, feature_dim * 3, bias=qkv_bias)
        self.projection = torch.nn.Linear(feature_dim, feature_dim)
        self.projection_dropout = torch.nn.Dropout(p_dropout_projection)
        self.softmax = torch.nn.Softmax(dim=-1)
        self.rpe = RelativePositionalEncoding(patch_size, num_heads) if self.enable_rpe else None

    def forward(  # pylint: disable=too-many-positional-arguments, disable=too-many-locals
        self,
        features: torch.Tensor,
        serialization_order: torch.Tensor,
        serialization_inverse: torch.Tensor,
        padding_indices: torch.Tensor,
        unpadding_indices: torch.Tensor,
        patch_offsets: torch.Tensor,
        relative_positions: Optional[Tuple[torch.Tensor]] = None,
    ) -> torch.Tensor:
        r"""
        Forward pass of the Serialized Attention module.

        Args:
            features: Input features.
            serialization_order: Order of the voxels in the serialization.
            serialization_inverse: Inverse of the order of the voxels in the serialization.
            padding_indices: Indices to be applied into :code:`features` (or other tensors of length :math:`V`) to
                obtain a padded version of the point clouds to multiples of the patch size.
            unpadding_indices: Indices to be applied into padded tensors of length :math:`V_{pad}` to get back the
                unpadded version of the tensor.
            patch_offsets: Offsets of the patches after padding.
            relative_positions: Tuple for each serialization curve. For each patch, these tensors contain the positions
                of all voxels in the patch relative to each voxel in the patch. Since this is only needed for the
                relative positional encoding (RPE), it can be set to `None` if RPE is not enabled.

        Returns:
            Output features.

        Raises:
            ValueError: If :code:`relative_positions` is :math:`None` while :code:`enable_rpe` is :math:`True`.

        Shape:
            - :code:`features`: :math:`(V, D)`
            - :code:`serialization_order`: :math:`(S, V)`
            - :code:`serialization_inverse`: :math:`(S, V)`
            - :code:`padding_indices`: :math:`(V_{pad})`
            - :code:`unpadding_indices`: :math:`(V)`
            - :code:`patch_offsets`: :math:`(O)`
            - :code:`relative_positions`: tuple of size :math:`S`, each element is a tensor: :math:`(P, K, K, 3)`
            - Output: :math:`(V, D)`

            | where
            |
            | :math:`V = \text{ number of voxels}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`S = \text{ number of curves used for serialization}`
            | :math:`(V_{pad}) = \text{ number of voxels after padding}`
            | :math:`(O) = \text{ sum[ceil(point cloud size / patch_size) for all point clouds]}`
            | :math:`P = \text{ number of patches}`
            | :math:`K = \text{ patch size}`
        """

        if self.enable_rpe and relative_positions is None:
            raise ValueError("Relative positions have to be provided to use Relative Position Encoding.")

        H = self.num_heads  # pylint: disable=invalid-name
        K = self.patch_size  # pylint: disable=invalid-name
        D = self.feature_dim  # pylint: disable=invalid-name

        order = serialization_order[self.order_index][padding_indices]
        order_reversal = unpadding_indices[serialization_inverse[self.order_index]]

        # padding and reshape feat and batch for serialized point patch
        qkv = self.qkv(features)[order]  # shape (V_pad, D * 3)

        if not self.enable_flash:
            # encode and reshape qkv: (V_pad // K, K, 3, H, D // H) => (3, V_pad // K, H, K, D // H)
            q, k, v = qkv.reshape(-1, K, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(dim=0)
            if self.upcast_attention:
                q = q.float()
                k = k.float()
            attn = (q * self.scale) @ k.transpose(-2, -1)  # (V_pad // K, H, K, K)
            if self.rpe is not None:
                r = self.rpe(cast(Tuple[torch.Tensor], relative_positions)[self.order_index])
                attn += r
            if self.upcast_softmax:
                attn = attn.float()
            attn = self.softmax(attn)
            attn = self.attention_dropout(attn).to(qkv.dtype)
            features = (attn @ v).transpose(1, 2).reshape(-1, D)  # shape (V_pad, D)
        else:
            # flash attention is imported here because it might not be available on all systems
            import flash_attn  # pylint: disable=import-outside-toplevel, import-error

            features = flash_attn.flash_attn_varlen_qkvpacked_func(
                qkv.half().reshape(-1, 3, H, D // H),
                patch_offsets,
                max_seqlen=self.patch_size,
                dropout_p=self.p_dropout_attention if self.training else 0,
                softmax_scale=self.scale,
                deterministic=0,
            ).reshape(-1, D)
            features = features.to(qkv.dtype)
        features = features[order_reversal]

        features = self.projection(features)
        features = self.projection_dropout(features)
        return features
