"""Functional full-module LoRA for the plain OpenPI π0.5 parameter tree.

Expand the frozen base once, then optimize only the separate adapter pytree.
Each equation contracts rank r, retaining scan layer l and any packed
key/value or gate axis g independently. No checkpoint I/O is performed.
"""

from math import prod

import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict


_VISION = "PaliGemma/img/Transformer/encoderblock"
_ATTENTION = f"{_VISION}/MultiHeadDotProductAttention_0"
_LAYERS = "PaliGemma/llm/layers"


def _targets() -> dict[str, tuple[str, int]]:
    targets = {
        "PaliGemma/img/embedding/kernel": ("xycr,ro->xyco", 1),
        "PaliGemma/img/head/kernel": ("ir,ro->io", 1),
        f"{_VISION}/MlpBlock_0/Dense_0/kernel": ("lir,lro->lio", 1),
        f"{_VISION}/MlpBlock_0/Dense_1/kernel": ("lir,lro->lio", 1),
        f"{_ATTENTION}/out/kernel": ("lhdr,lro->lhdo", 1),
        f"{_LAYERS}/pre_attention_norm_1/Dense_0/kernel": ("lir,lro->lio", 2),
        f"{_LAYERS}/pre_ffw_norm_1/Dense_0/kernel": ("lir,lro->lio", 2),
        "PaliGemma/llm/final_norm_1/Dense_0/kernel": ("ir,ro->io", 2),
        "time_mlp_in/kernel": ("ir,ro->io", 1),
        "time_mlp_out/kernel": ("ir,ro->io", 1),
        "action_in_proj/kernel": ("ir,ro->io", 2),
        "action_out_proj/kernel": ("ir,ro->io", 2),
    }
    for name in ("query", "key", "value"):
        targets[f"{_ATTENTION}/{name}/kernel"] = ("lir,lrhd->lihd", 1)
    for suffix, multiplier in (("", 1), ("_1", 2)):
        attention = f"{_LAYERS}/attn"
        targets[f"{attention}/q_einsum{suffix}/w"] = ("lir,lrhd->lhid", multiplier)
        targets[f"{attention}/kv_einsum{suffix}/w"] = ("lgir,lgrhd->lghid", multiplier)
        targets[f"{attention}/attn_vec_einsum{suffix}/w"] = ("lhdr,lro->lhdo", multiplier)
        targets[f"{_LAYERS}/mlp{suffix}/gating_einsum"] = ("lgir,lgro->lgio", multiplier)
        targets[f"{_LAYERS}/mlp{suffix}/linear"] = ("lir,lro->lio", multiplier)
    return targets


_TARGETS = _targets()


def expand_actions(params: dict) -> dict:
    """Zero-extend both action kernels and the output bias without mutating the base.

    Args:
        params: Plain restored π0.5 parameters with 32 or already 54 actions.

    Returns:
        A 54-action tree preserving the original channels, dtypes and input bias.

    Raises:
        ValueError: The action projections are missing or inconsistent.
    """
    try:
        inputs = params["action_in_proj"]
        outputs = params["action_out_proj"]
        incoming = inputs["kernel"]
        outgoing = outputs["kernel"]
        bias = outputs["bias"]
    except KeyError as error:
        raise ValueError(f"Missing action projection parameter: {error}") from error
    if (
        incoming.ndim != 2
        or incoming.shape[0] not in (32, 54)
        or outgoing.shape != incoming.shape[::-1]
        or bias.shape != incoming.shape[:1]
    ):
        raise ValueError(f"Incompatible action shapes: {incoming.shape}, {outgoing.shape}, {bias.shape}")
    padding = 54 - incoming.shape[0]
    return {
        **params,
        "action_in_proj": {**inputs, "kernel": jnp.pad(incoming, ((0, padding), (0, 0)))},
        "action_out_proj": {
            **outputs,
            "kernel": jnp.pad(outgoing, ((0, 0), (0, padding))),
            "bias": jnp.pad(bias, (0, padding)),
        },
    }


def _weights(params: dict) -> dict:
    flat = flatten_dict(params, sep="/")
    missing = _TARGETS.keys() - flat.keys()
    frozen = {"bias", "scale", "pos_embedding", "input_embedding"}
    unexpected = [
        name for name in flat.keys() - _TARGETS.keys() if name.rsplit("/", 1)[-1] not in frozen
    ]
    if missing or unexpected:
        raise ValueError(f"Missing LoRA targets: {sorted(missing)}; uncovered: {sorted(unexpected)}")
    return flat


def _factor_shapes(name: str, shape: tuple, rank: int) -> tuple[tuple, tuple]:
    equation, _ = _TARGETS[name]
    factors, output = equation.split("->")
    if len(shape) != len(output) or min(shape) < 1 or rank < 1:
        raise ValueError(f"Invalid LoRA layout for {name}: {shape}, rank={rank}")
    sizes = dict(zip(output, shape, strict=True), r=rank)
    left, right = factors.split(",")
    return tuple(map(sizes.get, left)), tuple(map(sizes.get, right))


def init_adapters(params: dict, key: jax.Array, rank: int = 16) -> dict:
    """Initialize independent float32 factors with exactly zero initial update.

    Args:
        params: Plain π0.5 tree, normally returned by expand_actions.
        key: JAX PRNG key for independent left factors.
        rank: Positive static base rank. Action expert, Ada and action I/O use
            twice this rank. The LoRA multiplier alpha/rank is one.

    Returns:
        A pytree keyed by slash-separated target path, each holding a random
        factor 'a' and a zero factor 'b'. Scan layers retain their leading axis.

    Raises:
        ValueError: Invalid rank, missing target or unsupported weight layout.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError(f"Expected a positive integer LoRA rank, got {rank!r}")
    flat = _weights(params)
    adapters = {}
    for index, (name, (_, multiplier)) in enumerate(_TARGETS.items()):
        left, right = _factor_shapes(name, flat[name].shape, rank * multiplier)
        subkey = jax.random.fold_in(key, index)
        adapters[name] = {
            "a": jax.random.normal(subkey, left, dtype=jnp.float32) * 0.01,
            "b": jnp.zeros(right, dtype=jnp.float32),
        }
    return adapters


def _validate(flat: dict, adapters: dict) -> None:
    missing = _TARGETS.keys() - adapters.keys()
    extra = adapters.keys() - _TARGETS.keys()
    if missing or extra:
        raise ValueError(f"Missing adapters: {sorted(missing)}; unexpected: {sorted(extra)}")
    depths = {}
    for name, (equation, _) in _TARGETS.items():
        factors = adapters[name]
        if set(factors) != {"a", "b"} or not factors["a"].shape:
            raise ValueError(f"Expected factors a and b for {name}")
        shape = flat[name].shape
        actual = factors["a"].shape, factors["b"].shape
        expected = _factor_shapes(name, shape, actual[0][-1])
        if actual != expected:
            raise ValueError(f"Invalid factors for {name}: {actual}, expected {expected}")
        if equation.startswith("l"):
            stack = name.split("/")[1]
            if depths.setdefault(stack, shape[0]) != shape[0]:
                raise ValueError(f"Inconsistent scan depth for {name}: {shape[0]}")


def merge(params: dict, adapters: dict) -> dict:
    """Apply LoRA updates functionally, retaining each base weight's dtype.

    Args:
        params: Frozen plain parameter tree matching the adapter initialization.
        adapters: Trainable factors from init_adapters.

    Returns:
        A plain model tree. The operation supports JIT and adapter gradients.

    Raises:
        ValueError: Missing, unexpected or incompatible targets or factors.
    """
    flat = _weights(params)
    _validate(flat, adapters)
    for name, (equation, _) in _TARGETS.items():
        weight = flat[name]
        factors = adapters[name]
        delta = jnp.einsum(equation, factors["a"], factors["b"])
        flat[name] = (weight + delta).astype(weight.dtype)
    return unflatten_dict(flat, sep="/")


def coverage(params: dict, adapters: dict) -> dict:
    """Audit every projection using shape metadata only, without merging.

    Args:
        params: Plain model tree of arrays or JAX shape descriptors.
        adapters: Matching adapter tree of arrays or shape descriptors.

    Returns:
        JSON-compatible target list, scan-expanded count and parameter count.

    Raises:
        ValueError: Missing, unexpected or incompatible targets or factors.
    """
    flat = _weights(params)
    _validate(flat, adapters)
    targets = []
    for name, (equation, _) in _TARGETS.items():
        shape = flat[name].shape
        targets.append({
            "key": name,
            "shape": list(shape),
            "layers": shape[0] if equation.startswith("l") else 1,
            "rank": adapters[name]["a"].shape[-1],
        })
    return {
        "targets": targets,
        "target_count": len(targets),
        "layer_count": sum(target["layers"] for target in targets),
        "adapter_params": sum(prod(leaf.shape) for leaf in jax.tree.leaves(adapters)),
    }
