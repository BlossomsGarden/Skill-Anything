"""Monocular OpenPI π0.5 flow matching with an auxiliary normal-force head.

The caller supplies expanded base weights, LoRA factors and tokenized prompts
including the discrete robot state. Images are RGB [B,height,width,3], uint8
or floats in [-1,1]. No augmentation, tokenizer or statistics are fitted here.
"""

import jax
import jax.numpy as jnp
from openpi.models import model, pi0, pi0_config

from . import lora
from .dataset import HAND_INDICES


_ACTIONS = 54
_REGIONS = 12
_CAMERA = "base_0_rgb"


def init_head(key: jax.Array) -> dict:
    """Initialize the trainable linear readout from the π0.5 action expert.

    Args:
        key: JAX initialization key independent of the adapter key.

    Returns:
        Float32 kernel and bias mapping each suffix token to 12 standardized
        normal forces. The output is intentionally signed and unbounded.
    """
    width = 1024
    return {
        "kernel": jax.random.normal(key, (width, _REGIONS), dtype=jnp.float32) / width**0.5,
        "bias": jnp.zeros((_REGIONS,), dtype=jnp.float32),
    }


def _observation(batch: dict) -> model.Observation:
    image = jnp.asarray(batch["image"])
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError(f"Expected RGB [B,height,width,3], got {image.shape}")
    if image.dtype == jnp.uint8:
        image = image.astype(jnp.float32) / 127.5 - 1.0
    elif jnp.issubdtype(image.dtype, jnp.floating):
        image = image.astype(jnp.float32)
    else:
        raise ValueError(f"Unsupported RGB dtype: {image.dtype}")
    size = image.shape[0]
    state = jnp.asarray(batch["state"], dtype=jnp.float32)
    tokens = jnp.asarray(batch["tokens"], dtype=jnp.int32)
    token_mask = jnp.asarray(batch["token_mask"], dtype=jnp.bool_)
    if state.shape != (size, _ACTIONS):
        raise ValueError(f"Expected state [{size},{_ACTIONS}], got {state.shape}")
    if tokens.ndim != 2 or tokens.shape[0] != size or tokens.shape != token_mask.shape:
        raise ValueError(f"Expected tokens and token_mask [B,T], got {tokens.shape}, {token_mask.shape}")
    observation = model.Observation(
        images={_CAMERA: image},
        image_masks={_CAMERA: jnp.ones((size,), dtype=jnp.bool_)},
        state=state,
        tokenized_prompt=tokens,
        tokenized_prompt_mask=token_mask,
    )
    return model.preprocess_observation(None, observation, train=False, image_keys=(_CAMERA,))


def _network(base: dict, adapters: dict, horizon: int, token_length: int) -> pi0.Pi0:
    config = pi0_config.Pi0Config(
        pi05=True,
        action_dim=_ACTIONS,
        action_horizon=horizon,
        max_token_len=token_length,
    )
    weights = lora.merge(jax.lax.stop_gradient(base), adapters)
    return config.load(weights, remove_extra_params=False)


def _masked_mse(prediction: jax.Array, target: jax.Array, mask: jax.Array) -> jax.Array:
    valid = jnp.broadcast_to(mask, target.shape)
    residual = jnp.where(valid, prediction.astype(jnp.float32) - target, 0.0)
    return jnp.sum(jnp.square(residual)) / jnp.maximum(jnp.sum(valid), 1)


def loss(
    base: dict,
    adapters: dict,
    head: dict,
    batch: dict,
    key: jax.Array,
    force_weight: float | jax.Array,
    hand_motion_weight: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the masked flow objective and per-action future force supervision.

    Args:
        base: Frozen plain 54-action tree from lora.expand_actions.
        adapters: Trainable full-module LoRA tree.
        head: Trainable parameters from init_head.
        batch: Single image per example, state [B,54], tokens and token_mask
            [B,T], normalized actions [B,H,54] and standardized forces [B,H,12]
            aligned to those future commands. Optional boolean mask [B,H]
            excludes padding from attention and both losses. Optional force_mask
            [B,H,12] additionally excludes unavailable force labels.
        key: Fresh JAX key for flow times and noise.
        force_weight: Scalar multiplier for the force MSE.
        hand_motion_weight: Static weight for adjacent clean hand target differences.

    Returns:
        Scalar total and unweighted flow, force and optional hand motion metrics.
        Differentiate with argnums=(1, 2) and has_aux=True.

    Raises:
        ValueError: Batch dimensions or model weight shapes are inconsistent.
    """
    observation = _observation(batch)
    actions = jnp.asarray(batch["actions"], dtype=jnp.float32)
    forces = jnp.asarray(batch["forces"], dtype=jnp.float32)
    size = observation.state.shape[0]
    if actions.ndim != 3 or actions.shape[::2] != (size, _ACTIONS) or not actions.shape[1]:
        raise ValueError(f"Expected actions [{size},H,{_ACTIONS}], got {actions.shape}")
    if forces.shape != (*actions.shape[:2], _REGIONS):
        raise ValueError(f"Expected aligned forces [B,H,{_REGIONS}], got {forces.shape}")
    valid = jnp.asarray(batch.get("mask", jnp.ones(actions.shape[:2], dtype=bool)), dtype=bool)
    force_valid = jnp.asarray(batch.get("force_mask", jnp.ones(forces.shape, dtype=bool)), dtype=bool)
    if valid.shape != actions.shape[:2] or force_valid.shape != forces.shape:
        raise ValueError(f"Invalid mask shapes: {valid.shape}, {force_valid.shape}")
    network = _network(base, adapters, actions.shape[1], observation.tokenized_prompt.shape[1])
    _, noise_key, time_key = jax.random.split(key, 3)
    noise = jax.random.normal(noise_key, actions.shape, dtype=jnp.float32)
    time = jax.random.beta(time_key, 1.5, 1.0, (size,), dtype=jnp.float32) * 0.999 + 0.001
    fraction = time[:, None, None]
    actions = jnp.where(valid[..., None], actions, 0.0)
    noisy = fraction * noise + (1.0 - fraction) * actions
    prefix, prefix_mask, prefix_ar = network.embed_prefix(observation)
    suffix, suffix_mask, suffix_ar, condition = network.embed_suffix(observation, noisy, time)
    mask = jnp.concatenate((prefix_mask, suffix_mask & valid), axis=1)
    attention = pi0.make_attn_mask(mask, jnp.concatenate((prefix_ar, suffix_ar)))
    (_, hidden), _ = network.PaliGemma.llm(
        [prefix, suffix],
        mask=attention,
        positions=jnp.cumsum(mask, axis=1) - 1,
        adarms_cond=[None, condition],
    )
    velocity = network.action_out_proj(hidden)
    predicted = hidden.astype(jnp.float32) @ head["kernel"] + head["bias"]
    flow = _masked_mse(velocity, noise - actions, valid[..., None])
    force = _masked_mse(predicted, forces, valid[..., None] & force_valid)
    total = flow + force_weight * force
    metrics = {"flow": flow, "force": force}
    if hand_motion_weight:
        clean = noisy - fraction * velocity.astype(jnp.float32)
        pairs = valid[:, 1:] & valid[:, :-1]
        motion = _masked_mse(jnp.diff(clean[..., HAND_INDICES], axis=1),
                             jnp.diff(actions[..., HAND_INDICES], axis=1), pairs[..., None])
        metrics["hand_motion"] = motion
        total += hand_motion_weight * motion
    return total, metrics


def sample(
    base: dict,
    adapters: dict,
    batch: dict,
    key: jax.Array,
    horizon: int,
    num_steps: int = 10,
) -> jax.Array:
    """Sample normalized actions with a cached monocular prefix and Euler flow.

    Args:
        base: Frozen plain 54-action parameter tree.
        adapters: Full-module LoRA factors for the policy.
        batch: Only image, state [B,54], tokens and token_mask [B,T] are read.
        key: JAX key for the initial Gaussian noise.
        horizon: Positive static action chunk length used for training.
        num_steps: Positive static number of integration steps from time 1 to 0.

    Returns:
        Unclipped float32 actions [B,horizon,54], without denormalization.

    Raises:
        ValueError: Invalid horizon, step count, observation or weight shapes.
    """
    if horizon < 1 or num_steps < 1:
        raise ValueError("horizon and num_steps must be positive")
    observation = _observation(batch)
    network = _network(base, adapters, horizon, observation.tokenized_prompt.shape[1])
    size = observation.state.shape[0]
    prefix, prefix_mask, prefix_ar = network.embed_prefix(observation)
    _, cache = network.PaliGemma.llm(
        [prefix, None],
        mask=pi0.make_attn_mask(prefix_mask, prefix_ar),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )
    visible = jnp.broadcast_to(prefix_mask[:, None, :], (size, horizon, prefix.shape[1]))
    offset = jnp.sum(prefix_mask, axis=1, keepdims=True)

    def step(index: int, actions: jax.Array) -> jax.Array:
        time = jnp.full((size,), 1.0 - index / num_steps, dtype=jnp.float32)
        suffix, mask, suffix_ar, condition = network.embed_suffix(observation, actions, time)
        attention = jnp.concatenate((visible, pi0.make_attn_mask(mask, suffix_ar)), axis=-1)
        (_, hidden), _ = network.PaliGemma.llm(
            [None, suffix],
            mask=attention,
            positions=offset + jnp.cumsum(mask, axis=1) - 1,
            kv_cache=cache,
            adarms_cond=[None, condition],
        )
        return actions - network.action_out_proj(hidden).astype(jnp.float32) / num_steps

    noise = jax.random.normal(key, (size, horizon, _ACTIONS), dtype=jnp.float32)
    return jax.lax.fori_loop(0, num_steps, step, noise)
