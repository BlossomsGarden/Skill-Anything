"""Four-view π0.5 flow policy for S2's 72-channel transition targets.

Three views are robot RGB cameras; the fourth is a deterministic tiled image
of ten fingertip indentation maps. The same pretrained SigLIP image encoder
processes all four, so no uninitialized tactile encoder is hidden in the path.
"""

import jax
import jax.numpy as jnp
from openpi.models import model, pi0, pi0_config

from . import s2_fk, s2_lora


IMAGE_KEYS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right", "s2_tactile")
ACTION_DIM = 72
STATE_DIM = 58


def _observation(batch: dict) -> model.Observation:
    images = {}
    size = None
    if set(batch["images"]) != set(IMAGE_KEYS):
        raise ValueError("Expected three S2 RGB views and one tactile mosaic")
    for name in IMAGE_KEYS:
        image = jnp.asarray(batch["images"][name])
        if image.ndim != 4 or image.shape[1:] != (224, 224, 3):
            raise ValueError(f"Expected {name} RGB [B,224,224,3], got {image.shape}")
        if size is not None and image.shape[0] != size:
            raise ValueError("S2 camera batch sizes differ")
        size = image.shape[0]
        if image.dtype == jnp.uint8:
            image = image.astype(jnp.float32) / 127.5 - 1.0
        elif not jnp.issubdtype(image.dtype, jnp.floating):
            raise ValueError(f"Invalid S2 image dtype: {image.dtype}")
        images[name] = image
    state = jnp.asarray(batch["state"], dtype=jnp.float32)
    tokens = jnp.asarray(batch["tokens"], dtype=jnp.int32)
    mask = jnp.asarray(batch["token_mask"], dtype=jnp.bool_)
    if state.shape != (size, STATE_DIM) or tokens.ndim != 2 or tokens.shape != mask.shape or tokens.shape[0] != size:
        raise ValueError("Expected state [B,58] and aligned token masks [B,T]")
    observation = model.Observation(
        images=images,
        image_masks={name: jnp.ones((size,), dtype=jnp.bool_) for name in IMAGE_KEYS},
        state=state,
        tokenized_prompt=tokens,
        tokenized_prompt_mask=mask,
    )
    return model.preprocess_observation(None, observation, train=False, image_keys=IMAGE_KEYS)


def _network(base: dict, adapters: dict, horizon: int, token_length: int) -> pi0.Pi0:
    weights = s2_lora.merge(jax.lax.stop_gradient(base), adapters)
    incoming = weights["action_in_proj"]["kernel"]
    outgoing = weights["action_out_proj"]["kernel"]
    bias = weights["action_out_proj"]["bias"]
    if incoming.shape[0] != ACTION_DIM or outgoing.shape != incoming.shape[::-1] or bias.shape != (ACTION_DIM,):
        raise ValueError("S2 π0.5 input/output head must have exactly 72 channels")
    config = pi0_config.Pi0Config(pi05=True, action_dim=ACTION_DIM,
                                  action_horizon=horizon, max_token_len=token_length)
    return config.load(weights, remove_extra_params=False)


def _fk_error(chains: tuple[s2_fk.BodyChain, ...], predicted: jax.Array,
              target: jax.Array) -> jax.Array:
    """Sum two TCP, ten fingertip and eight thumb-relative squared meter errors."""
    if len(chains) != 12:
        raise ValueError("S2 FK requires two TCP and ten ordered fingertip chains")
    candidate = jnp.stack([s2_fk.forward(chain, predicted)[0] for chain in chains], axis=-2)
    reference = jnp.stack([s2_fk.forward(chain, target)[0] for chain in chains], axis=-2)
    tcp_error = jnp.sum(jnp.square(candidate[..., :2, :] - reference[..., :2, :]), axis=(-1, -2))
    tips = candidate[..., 2:, :].reshape(*candidate.shape[:-2], 2, 5, 3)
    true_tips = reference[..., 2:, :].reshape(*reference.shape[:-2], 2, 5, 3)
    tip_error = jnp.sum(jnp.square(tips - true_tips), axis=(-1, -2, -3))
    relative = tips[..., 1:, :] - tips[..., :1, :]
    true_relative = true_tips[..., 1:, :] - true_tips[..., :1, :]
    pinch_error = jnp.sum(jnp.square(relative - true_relative), axis=(-1, -2, -3))
    return jnp.mean(tcp_error + tip_error + 2.0 * pinch_error)


def loss(base: dict, adapters: dict, batch: dict, key: jax.Array,
         fk_chains: tuple[s2_fk.BodyChain, ...] = (), fk_weight: float = 0.0
         ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Train the S2 action head and all LoRA targets by flow matching.

    Args:
        base: Frozen 72-channel parameter tree from ``s2_lora.expand_actions``.
        adapters: Trainable full-module LoRA factors.
        batch: Four images, normalized state ``[B,58]``, prompt tokens,
            normalized actions ``[B,H,72]``, physical window anchor ``[B,58]``
            and next joints ``[B,H,58]``, and action center/scale ``[72]``.
        key: Independent random key for flow noise and time.
        fk_chains: Two TCP and ten ordered fingertip body/site chains.
        fk_weight: Nonnegative scalar coefficient for FK position MSE in m².

    Returns:
        Scalar differentiable loss and flow/FK metrics. Gradients with respect
        to the adapters use ``jax.value_and_grad(..., argnums=1, has_aux=True)``.

    Raises:
        ValueError: Invalid image, state, action or FK dimensions.
    """
    observation = _observation(batch)
    actions = jnp.asarray(batch["actions"], dtype=jnp.float32)
    size = observation.state.shape[0]
    if actions.ndim != 3 or actions.shape[0] != size or actions.shape[2] != ACTION_DIM or not actions.shape[1]:
        raise ValueError("Expected S2 normalized actions [B,H,72]")
    if fk_weight < 0 or (fk_weight and not fk_chains):
        raise ValueError("FK supervision requires chains and a nonnegative weight")
    network = _network(base, adapters, actions.shape[1], observation.tokenized_prompt.shape[1])
    _, noise_key, time_key = jax.random.split(key, 3)
    noise = jax.random.normal(noise_key, actions.shape, dtype=jnp.float32)
    time = jax.random.beta(time_key, 1.5, 1.0, (size,), dtype=jnp.float32) * 0.999 + 0.001
    fraction = time[:, None, None]
    noisy = fraction * noise + (1.0 - fraction) * actions
    prefix, prefix_mask, prefix_ar = network.embed_prefix(observation)
    suffix, suffix_mask, suffix_ar, condition = network.embed_suffix(observation, noisy, time)
    mask = jnp.concatenate((prefix_mask, suffix_mask), axis=1)
    attention = pi0.make_attn_mask(mask, jnp.concatenate((prefix_ar, suffix_ar)))
    (_, hidden), _ = network.PaliGemma.llm(
        [prefix, suffix], mask=attention, positions=jnp.cumsum(mask, axis=1) - 1,
        adarms_cond=[None, condition],
    )
    velocity = network.action_out_proj(hidden).astype(jnp.float32)
    flow = jnp.mean(jnp.square(velocity - (noise - actions)))
    total = flow
    metrics = {"flow": flow}
    if fk_weight:
        anchor = jnp.asarray(batch["anchor_joints"], dtype=jnp.float32)
        following = jnp.asarray(batch["next_joints"], dtype=jnp.float32)
        center = jnp.asarray(batch["action_center"], dtype=jnp.float32)
        scale = jnp.asarray(batch["action_scale"], dtype=jnp.float32)
        if (anchor.shape != (size, STATE_DIM)
                or following.shape != (size, actions.shape[1], STATE_DIM)
                or center.shape != (ACTION_DIM,)
                or scale.shape != (ACTION_DIM,)):
            raise ValueError("Invalid S2 FK target or normalization dimensions")
        clean = (noisy - fraction * velocity) * scale + center
        predicted = jnp.concatenate((anchor[:, None, :14] + clean[..., :14],
                                     clean[..., 14:58]), axis=-1)
        physical_targets = actions * scale + center
        target = jnp.concatenate((following[..., :14], physical_targets[..., 14:58]), axis=-1)
        fk_error = _fk_error(fk_chains, predicted, target)
        total = total + fk_weight * fk_error
        metrics["fk_position_m2"] = fk_error
    return total, metrics


def sample(base: dict, adapters: dict, batch: dict, key: jax.Array,
           horizon: int, num_steps: int = 10) -> jax.Array:
    """Draw normalized S2 72-channel chunks from a four-view prefix.

    Args:
        base: Frozen 72-channel π0.5 weights.
        adapters: Trained LoRA factors.
        batch: Three RGB images, tactile mosaic, state and prompt tokens.
        key: Gaussian sampling key.
        horizon: Positive action chunk length.
        num_steps: Positive Euler flow steps from time one to zero.

    Returns:
        Normalized actions ``[B,horizon,72]`` without safety clipping.
    """
    if horizon < 1 or num_steps < 1:
        raise ValueError("Expected positive horizon and flow steps")
    observation = _observation(batch)
    network = _network(base, adapters, horizon, observation.tokenized_prompt.shape[1])
    size = observation.state.shape[0]
    prefix, prefix_mask, prefix_ar = network.embed_prefix(observation)
    _, cache = network.PaliGemma.llm(
        [prefix, None], mask=pi0.make_attn_mask(prefix_mask, prefix_ar),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )
    visible = jnp.broadcast_to(prefix_mask[:, None, :], (size, horizon, prefix.shape[1]))
    offset = jnp.sum(prefix_mask, axis=1, keepdims=True)

    def step(index: int, actions: jax.Array) -> jax.Array:
        time = jnp.full((size,), 1.0 - index / num_steps, dtype=jnp.float32)
        suffix, mask, suffix_ar, condition = network.embed_suffix(observation, actions, time)
        attention = jnp.concatenate((visible, pi0.make_attn_mask(mask, suffix_ar)), axis=-1)
        (_, hidden), _ = network.PaliGemma.llm(
            [None, suffix], mask=attention,
            positions=offset + jnp.cumsum(mask, axis=1) - 1,
            kv_cache=cache, adarms_cond=[None, condition],
        )
        return actions - network.action_out_proj(hidden).astype(jnp.float32) / num_steps

    noise = jax.random.normal(key, (size, horizon, ACTION_DIM), dtype=jnp.float32)
    return jax.lax.fori_loop(0, num_steps, step, noise)
