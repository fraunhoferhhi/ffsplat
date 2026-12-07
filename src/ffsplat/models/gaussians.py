import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..models.fields import Field, FieldDict


def attr_tensor_str(data: Tensor, num_primitives: int | None = None) -> str:
    """Return a compact string representation of the attribute."""

    def format_shape(shape: tuple) -> str:
        dims = []
        for d in shape:
            if num_primitives is not None and d == num_primitives:
                dims.append("N")
            else:
                dims.append(str(d))
        return ", ".join(dims)

    return f"({format_shape(data.shape)}) [{data.min():.3g}, {data.max():.3g}]"


@dataclass
class Gaussians:
    means: Field
    quaternions: Field
    scales: Field
    opacities: Field
    sh: Field

    def __str__(self) -> str:
        """Return a compact string representation of the Gaussians."""
        try:
            N = self.num_gaussians
            n_display = f"{N:,}"
        except ValueError:
            N = None
            n_display = "?"

        attrs = [f"{name}: {attr_tensor_str(attr, N)}" for name, attr in self.to_dict().items()]

        return f"Gaussians(N={n_display}, sh_degree={self.sh_degree}, device={self.device})\n  " + "\n  ".join(attrs)

    @property
    def num_gaussians(self) -> int:
        """Get the number of gaussians from means attribute."""
        return self.means.data.shape[0]

    @property
    def device(self) -> torch.device:
        return self.means.data.device

    def to(self, device: str | torch.device) -> "Gaussians":
        return Gaussians(
            means=self.means.to(device),
            quaternions=self.quaternions.to(device),
            scales=self.scales.to(device),
            opacities=self.opacities.to(device),
            sh=self.sh.to(device),
        )

    @property
    def sh_degree(self) -> int:
        # TODO check this implementation
        # Data shape is (N, num_coeffs, 3), where num_coeffs = (degree + 1)^2
        # So num_coeffs = shape[1], and we solve for degree
        return int(math.sqrt(self.sh.data.shape[1]) - 1)

    @staticmethod
    def _prepare_tensor(tensor: Tensor, device: torch.device | None = None) -> Tensor:
        tensor = tensor.detach().clone()
        if device is not None:
            tensor = tensor.to(device)
        return tensor

    @staticmethod
    def _ensure_channels_last(tensor: Tensor, expected_channels: int = 3) -> Tensor:
        if tensor.ndim != 3:
            raise ValueError(f"Expected a rank-3 tensor, got shape {tuple(tensor.shape)}.")
        if tensor.shape[-1] == expected_channels:
            return tensor
        if tensor.shape[1] == expected_channels:
            return tensor.permute(0, 2, 1)
        raise ValueError(f"Cannot infer channel dimension for tensor with shape {tuple(tensor.shape)}.")

    def to_field_dict(self) -> FieldDict:
        """Return a dictionary of copies of the fields."""
        return FieldDict({
            "means": self.means.copy(),
            "quaternions": self.quaternions.copy(),
            "scales": self.scales.copy(),
            "opacities": self.opacities.copy(),
            "sh": self.sh.copy(),
        })

    def to_dict(self) -> dict:
        return {
            "means": self.means.data,
            "quaternions": self.quaternions.data,
            "scales": self.scales.data,
            "opacities": self.opacities.data,
            "sh": self.sh.data,
        }

    def to_tensor_components(self) -> dict[str, Tensor]:
        """Return tensors keyed by the canonical ffsplat field names."""

        return self.to_dict()

    @classmethod
    def from_tensor_components(
        cls,
        *,
        means: Tensor,
        quaternions: Tensor,
        scales: Tensor,
        opacities: Tensor,
        sh: Tensor,
        device: torch.device | None = None,
        source: str = "tensor",
    ) -> "Gaussians":
        """Construct from the canonical ffsplat tensor layout."""

        means = cls._prepare_tensor(means, device)
        quaternions = cls._prepare_tensor(quaternions, device)
        scales = cls._prepare_tensor(scales, device)
        opacities = cls._prepare_tensor(opacities, device)
        if opacities.ndim == 1:
            opacities = opacities.unsqueeze(-1)

        sh = cls._ensure_channels_last(cls._prepare_tensor(sh, device))

        fields = {
            "means": Field.from_tensor(means, source=source, field_name="means"),
            "quaternions": Field.from_tensor(quaternions, source=source, field_name="quaternions"),
            "scales": Field.from_tensor(scales, source=source, field_name="scales"),
            "opacities": Field.from_tensor(opacities, source=source, field_name="opacities"),
            "sh": Field.from_tensor(sh, source=source, field_name="sh"),
        }

        return cls(**fields)

    @classmethod
    def from_tensor_components_view(
        cls,
        *,
        means: Tensor,
        quaternions: Tensor,
        scales: Tensor,
        opacities: Tensor,
        sh: Tensor,
        device: torch.device | None = None,
        source: str = "tensor",
    ) -> "Gaussians":
        """Construct Gaussians without detaching/cloning tensors.

        This is intended for training / fine-tuning code where gradients must
        flow back to the source tensors. Unlike from_tensor_components(), this
        does not copy tensors.
        """
        if device is not None:
            means = means.to(device, copy=False)
            quaternions = quaternions.to(device, copy=False)
            scales = scales.to(device, copy=False)
            opacities = opacities.to(device, copy=False)
            sh = sh.to(device, copy=False)

        if opacities.ndim == 1:
            opacities = opacities.unsqueeze(-1)

        sh = cls._ensure_channels_last(sh)

        return cls(
            means=Field.from_tensor(means, source=source, field_name="means"),
            quaternions=Field.from_tensor(quaternions, source=source, field_name="quaternions"),
            scales=Field.from_tensor(scales, source=source, field_name="scales"),
            opacities=Field.from_tensor(opacities, source=source, field_name="opacities"),
            sh=Field.from_tensor(sh, source=source, field_name="sh"),
        )
