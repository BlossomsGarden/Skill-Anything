"""Expand a frozen plain π0.5 action projection to the S2 72-channel contract."""

import jax.numpy as jnp

from . import lora


ACTION_DIM = 72


def expand_actions(params: dict) -> dict:
    """Zero-extend 32-, 54- or 72-channel action projections to 72.

    Args:
        params: Plain restored π0.5 parameter tree, without LoRA wrappers.

    Returns:
        New tree with input kernel ``[72,D]``, output kernel ``[D,72]`` and
        output bias ``[72]``, preserving original channels and dtypes.

    Raises:
        ValueError: Projections are missing or have incompatible dimensions.
    """
    try:
        inputs = params["action_in_proj"]
        outputs = params["action_out_proj"]
        incoming = inputs["kernel"]
        outgoing = outputs["kernel"]
        bias = outputs["bias"]
    except KeyError as error:
        raise ValueError(f"Missing S2 action projection: {error}") from error
    if (incoming.ndim != 2 or incoming.shape[0] not in (32, 54, ACTION_DIM)
            or outgoing.shape != incoming.shape[::-1] or bias.shape != incoming.shape[:1]):
        raise ValueError(f"Incompatible S2 action projections: {incoming.shape}, {outgoing.shape}, {bias.shape}")
    padding = ACTION_DIM - incoming.shape[0]
    return {
        **params,
        "action_in_proj": {**inputs, "kernel": jnp.pad(incoming, ((0, padding), (0, 0)))},
        "action_out_proj": {**outputs,
                            "kernel": jnp.pad(outgoing, ((0, 0), (0, padding))),
                            "bias": jnp.pad(bias, (0, padding))},
    }


init_adapters = lora.init_adapters
merge = lora.merge
coverage = lora.coverage
