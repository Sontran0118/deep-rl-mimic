"""Quaternion helpers in JAX, matching MuJoCo's conventions.

Quaternions are ``(w, x, y, z)``. ``sub_quat(qa, qb)`` and ``quat_to_vel``
reproduce ``mju_subQuat`` / ``mju_quat2Vel``: the rotation vector of
``conj(qb) * qa`` expressed in qb's frame, wrapped to the shortest arc.
"""
from __future__ import annotations

import jax.numpy as jnp


def quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q):
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_to_vel(q):
    """Rotation vector (angle * axis) of ``q``, angle wrapped into (-pi, pi]."""
    v = q[..., 1:]
    s = jnp.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * jnp.arctan2(s, q[..., :1])
    angle = jnp.where(angle > jnp.pi, angle - 2.0 * jnp.pi, angle)
    safe_s = jnp.where(s > 1e-12, s, 1.0)
    return jnp.where(s > 1e-12, v / safe_s * angle, 0.0)


def sub_quat(qa, qb):
    """``mju_subQuat(qa, qb)``: rotation taking qb to qa, in qb's frame."""
    return quat_to_vel(quat_mul(quat_conj(qb), qa))


def axis_angle_to_quat(axis, angle):
    """Normalized axis (zero axis -> identity) and angle -> quaternion."""
    n = jnp.linalg.norm(axis, axis=-1, keepdims=True)
    unit = jnp.where(n > 1e-8, axis / jnp.where(n > 1e-8, n, 1.0), 0.0)
    half = 0.5 * angle[..., None]
    q = jnp.concatenate([jnp.cos(half), unit * jnp.sin(half)], axis=-1)
    identity = jnp.zeros_like(q).at[..., 0].set(1.0)
    return jnp.where(n > 1e-8, q, identity)


def quat_to_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([
        jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def slerp(q0, q1, t):
    """Shortest-arc slerp; ``t`` broadcasts against the leading dims."""
    dot = jnp.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = jnp.where(dot < 0, -q1, q1)
    dot = jnp.abs(dot)
    t = jnp.asarray(t)[..., None] if jnp.ndim(t) == jnp.ndim(dot) - 1 else t
    theta = jnp.arccos(jnp.clip(dot, -1.0, 1.0))
    sin_theta = jnp.sin(theta)
    near = dot > 0.9995
    safe_sin = jnp.where(near, 1.0, sin_theta)
    w0 = jnp.where(near, 1.0 - t, jnp.sin((1.0 - t) * theta) / safe_sin)
    w1 = jnp.where(near, t, jnp.sin(t * theta) / safe_sin)
    q = w0 * q0 + w1 * q1
    return q / jnp.linalg.norm(q, axis=-1, keepdims=True)
