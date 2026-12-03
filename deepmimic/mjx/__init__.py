"""GPU (MJX/JAX) port of MimicEnv. Requires the optional ``mjx`` extra:

    pip install -e ".[mjx]"            # CPU JAX, for development and tests
    pip install -U "jax[cuda12]"       # on a CUDA machine, for GPU

Everything here mirrors the CPU implementation in ``deepmimic.envs`` and is
tested against it in ``tests/test_mjx_*.py``.
"""
