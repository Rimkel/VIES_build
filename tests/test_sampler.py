"""DDIM settings must not index beyond the checkpoint's diffusion schedule."""

import numpy as np
import pytest
from vies.methods.interpolation.ldmvfi.ldm.modules.diffusionmodules.util import (
    make_ddim_timesteps,
    make_ddim_sampling_parameters,
)


def test_every_configured_step_count_is_valid():
    for requested in range(10, 1001):
        steps = make_ddim_timesteps("uniform", requested, 1000, verbose=False)
        assert len(steps) == requested
        assert len(np.unique(steps)) == requested
        assert steps.min() >= 0 and steps.max() < 1000
        alphas = np.cumprod(1 - np.linspace(0.0015, 0.0195, 1000))
        sigma, current, previous = make_ddim_sampling_parameters(
            alphas, steps, 1.0, verbose=False
        )
        assert np.isfinite(sigma).all() and np.isfinite(current).all()
        assert (previous >= current).all()


def test_default_schedule_is_preserved():
    assert np.array_equal(
        make_ddim_timesteps("uniform", 200, 1000, False), np.arange(0, 1000, 5) + 1
    )


@pytest.mark.parametrize("steps", [0, 1001])
def test_out_of_range_step_count_fails(steps):
    with pytest.raises(ValueError):
        make_ddim_timesteps("uniform", steps, 1000, False)
