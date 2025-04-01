"""Tests for pointtorch.models.blocks.DropPath."""

from hypothesis import given, strategies as st
import pytest
import torch

from pointtorch_dev.models.blocks import DropPath


class TestDropPath:
    """Tests for pointtorch.models.blocks.DropPath."""

    @given(p=st.floats(min_value=0, max_value=1))
    @pytest.mark.parametrize("scale_by_keep", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, scale_by_keep: bool, p: float, device: str):
        drop_path = DropPath(p=p, scale_by_keep=scale_by_keep).to(device)
        assert isinstance(str(drop_path), str)

        input_tensor = torch.randn((1024, 4), dtype=torch.float).to(device)
        output_tensor = drop_path(input_tensor)

        assert input_tensor.size() == output_tensor.size()

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_dropping(self, device: str):
        """Tests that the DropPath method randomly drops some activations."""

        drop_path = DropPath(p=0.1, scale_by_keep=False).to(device)

        input_tensor = torch.randn((1024, 4), dtype=torch.float).to(device)
        output_tensor = drop_path(input_tensor)

        assert (
            torch.logical_or(
                output_tensor == input_tensor,
                output_tensor == torch.zeros_like(output_tensor),
            )
            .all()
            .item()
        )
