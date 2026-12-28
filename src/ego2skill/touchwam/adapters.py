"""Install scoped or non-VAE full-backbone LoRA on the regional TouchWAM."""

from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


@dataclass(frozen=True)
class Recipe:
    """LoRA ranks for the released regional TouchWAM.

    Attributes:
        action: Rank for action self/cross attention and feed-forward projections.
        touch: Rank for action reads, joint reads and history writes.
        video: Rank for the last six video self-attention layers; zero freezes video.
            Full-backbone mode applies this rank to the entire video DiT.
        full_backbone: Adapt every linear in the differentiable video, action,
            tactile and proprio streams, rather than selected projections.
    """

    action: int = 16
    touch: int = 8
    video: int = 0
    full_backbone: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.action <= 1024 and 1 <= self.touch <= 256 and 0 <= self.video <= 3072):
            raise ValueError("Invalid TouchWAM LoRA ranks")
        if self.full_backbone and not self.video:
            raise ValueError("Full-backbone LoRA requires a positive video rank")

    def targets(self) -> dict[str, int]:
        """Return scoped linear paths; full-backbone paths require a loaded graph."""
        if self.full_backbone:
            raise ValueError("Full-backbone targets require checkpoint or model inspection")
        targets = {}
        for index in range(30):
            block = f"action_backbone.blocks.{index}"
            for attention in ("self_attn", "cross_attn"):
                for projection in ("q", "k", "v", "o"):
                    targets[f"{block}.{attention}.{projection}"] = self.action
            for layer in (0, 2):
                targets[f"{block}.ffn.{layer}"] = self.action
            if self.video and index >= 24:
                for projection in ("q", "k", "v", "o"):
                    targets[f"video_backbone.dit.blocks.{index}.self_attn.{projection}"] = self.video
        for index in range(6):
            block = f"touch_v2.blocks.{index}"
            targets[f"{block}.action_read.1"] = self.touch
            for attention in ("read_va", "write_action"):
                for projection in ("q", "k", "v", "out"):
                    targets[f"{block}.{attention}.{projection}"] = self.touch
        return targets


_FULL = ("proprio_encoder", "action_backbone.action_encoder", "action_backbone.action_decoder")
_GATES = tuple(f"touch_v2.blocks.{index}.action_gate" for index in range(6))
_BACKBONES = {
    "video_backbone.dit.": "video",
    "action_backbone.": "action",
    "touch_v2.": "touch",
    "proprio_encoder.": "proprio",
    "proprio_history_encoder.": "proprio",
}


def _full_stream(name: str) -> str | None:
    if name == "touch_v2.observation_encoder" or name.startswith("touch_v2.observation_encoder."):
        return None
    if name in ("proprio_encoder", "proprio_history_encoder"):
        return "proprio"
    return next((stream for prefix, stream in _BACKBONES.items()
                 if name == prefix[:-1] or name.startswith(prefix)), None)


def _full_checkpoint_targets(file, recipe: Recipe) -> dict[str, int]:
    targets = {}
    for key in file.keys():
        if (not key.endswith((".weight", ".in_proj_weight"))
                or key.endswith("embedding.weight")):
            continue
        name = key if key.endswith(".in_proj_weight") else key.removesuffix(".weight")
        stream = _full_stream(name)
        if stream is not None and len(file.get_slice(key).get_shape()) == 2:
            targets[name] = recipe.video if stream == "video" else (
                recipe.touch if stream == "touch" else recipe.action)
    return targets


def _full_model_targets(model: nn.Module, recipe: Recipe) -> dict[str, int]:
    targets = {}
    for name, module in model.named_modules():
        stream = _full_stream(name)
        if stream is not None and isinstance(module, nn.Linear):
            targets[name] = recipe.video if stream == "video" else (
                recipe.touch if stream == "touch" else recipe.action)
        if stream is not None and isinstance(module, nn.MultiheadAttention) and module.in_proj_weight is not None:
            targets[name + ".in_proj_weight"] = recipe.video if stream == "video" else (
                recipe.touch if stream == "touch" else recipe.action)
    return targets


class _Delta(nn.Module):
    def __init__(self, weight: torch.Tensor, rank: int, generator: torch.Generator):
        super().__init__()
        rows, columns = weight.shape
        self.down = nn.Parameter(weight.new_empty(rank, columns))
        self.up = nn.Parameter(weight.new_zeros(rows, rank))
        nn.init.kaiming_uniform_(self.down, a=5**0.5, generator=generator)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Return the effective weight with alpha equal to the rank."""
        return weight + (self.up @ self.down).to(weight.dtype)


def _linear_lora_forward(layer: nn.Linear, values: torch.Tensor) -> torch.Tensor:
    """Add a rank-space residual without materializing a full-sized weight."""
    base = F.linear(values, layer.weight, layer.bias)
    residual = F.linear(F.linear(values, layer.lora_down), layer.lora_up)
    return base + residual


def inspect_checkpoint(checkpoint: Path, recipe: Recipe) -> dict[str, int]:
    """Validate the released weight layout and count trainables without allocating the base."""
    counts = dict(action=0, touch=0, video=0, interfaces=0)
    if recipe.full_backbone:
        counts["proprio"] = 0
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt", device="cpu") as file:
        targets = _full_checkpoint_targets(file, recipe) if recipe.full_backbone else recipe.targets()
        if not targets:
            raise ValueError("No TouchWAM LoRA targets in the checkpoint")
        for name, rank in targets.items():
            key = name if name.endswith(".in_proj_weight") else name + ".weight"
            rows, columns = file.get_slice(key).get_shape()
            stream = _full_stream(name) if recipe.full_backbone else name.split("_", 1)[0]
            counts[stream] += rank * (rows + columns)
        interfaces = () if recipe.full_backbone else zip(
            _FULL, ([4096, 80], [1024, 80], [80, 1024]), strict=True)
        for name, shape in interfaces:
            if file.get_slice(name + ".weight").get_shape() != shape:
                raise ValueError(f"Expected official unified 80-D projection: {name}")
            counts["interfaces"] += shape[0] * (shape[1] + 1)
        for name in _GATES:
            if file.get_slice(name).get_shape() != []:
                raise ValueError(f"Expected scalar gate: {name}")
            counts["touch"] += 1
    return counts


def install(model: nn.Module, recipe: Recipe, *, seed: int = 42) -> None:
    """Modify a freshly loaded regional TouchWAM before optimizer construction.

    Keeps the base frozen. Full-backbone video/action/proprio linears use a
    rank-space forward residual, avoiding effective full-matrix allocations.
    Tactile projections retain weight parametrization because official spectral
    guards read their weights functionally. Use the same seed across ranks.
    """
    if getattr(model, "model_version", None) != "touchwam_regions_v1":
        raise ValueError("Expected regional TouchWAM")
    if model.tactile_spec.get("action_write") != "history":
        raise ValueError("Only clean tactile history may condition the action stream")
    targets = _full_model_targets(model, recipe) if recipe.full_backbone else recipe.targets()
    if not targets:
        raise ValueError("No TouchWAM LoRA targets in the loaded architecture")
    full = () if recipe.full_backbone else _FULL
    modules = {}
    for name in (*targets, *full):
        module_name = name.removesuffix(".in_proj_weight")
        module = model.get_submodule(module_name)
        attribute = "in_proj_weight" if name.endswith(".in_proj_weight") else "weight"
        expected_type = nn.MultiheadAttention if attribute == "in_proj_weight" else nn.Linear
        if not isinstance(module, expected_type) or parametrize.is_parametrized(module, attribute):
            raise ValueError(f"Expected a fresh linear projection: {name}")
        if attribute == "weight" and ("lora_down" in module._parameters or "lora_up" in module._parameters):
            raise ValueError(f"LoRA is already installed: {name}")
        modules[name] = (module, attribute)
    gates = [model.get_parameter(name) for name in _GATES]
    generators = {
        device: torch.Generator(device=device).manual_seed(seed)
        for device in {getattr(modules[name][0], modules[name][1]).device for name in targets}
    }
    model.requires_grad_(False)
    for name, rank in targets.items():
        layer, attribute = modules[name]
        weight = getattr(layer, attribute)
        if recipe.full_backbone and not name.startswith("touch_v2.") and attribute == "weight":
            layer.register_parameter("lora_down", nn.Parameter(weight.new_empty(rank, weight.shape[1])))
            layer.register_parameter("lora_up", nn.Parameter(weight.new_zeros(weight.shape[0], rank)))
            nn.init.kaiming_uniform_(layer.lora_down, a=5**0.5, generator=generators[weight.device])
            layer.forward = MethodType(_linear_lora_forward, layer)
        else:
            delta = _Delta(weight, rank, generators[weight.device])
            parametrize.register_parametrization(layer, attribute, delta, unsafe=True)
    for name in full:
        modules[name][0].requires_grad_(True)
    for gate in gates:
        gate.requires_grad_(True)


@torch.no_grad()
def merge_adapter(model: nn.Module, adapter: Path, recipe: Recipe) -> None:
    """Load a matching trainer snapshot into a fresh identical base and merge in place.

    Use the same sensor migration, normalization and base revision as training.
    This restores policy parameters, not optimizer state.
    """
    install(model, recipe)
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    with safe_open(str(adapter), framework="pt", device="cpu") as file:
        keys = set(file.keys())
        if not params.keys() <= keys or (keys != params.keys() and keys != set(model.state_dict())):
            raise ValueError("Adapter keys do not match the selected TouchWAM profile")
        for name, parameter in params.items():
            if tuple(file.get_slice(name).get_shape()) != tuple(parameter.shape):
                raise ValueError(f"Incompatible adapter shape: {name}")
        for name, parameter in params.items():
            value = file.get_tensor(name)
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite adapter parameter: {name}")
            parameter.copy_(value)
    targets = _full_model_targets(model, recipe) if recipe.full_backbone else recipe.targets()
    for name in targets:
        attribute = "in_proj_weight" if name.endswith(".in_proj_weight") else "weight"
        module = model.get_submodule(name.removesuffix(".in_proj_weight"))
        if recipe.full_backbone and not name.startswith("touch_v2.") and attribute == "weight":
            module.weight.add_(module.lora_up @ module.lora_down)
            del module.forward
            del module.lora_down
            del module.lora_up
        else:
            parametrize.remove_parametrizations(module, attribute, leave_parametrized=True)
    model.requires_grad_(False)
    model.eval()
