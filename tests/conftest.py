import numpyro
import pytest
from numpyro.distributions.distribution import Distribution


@pytest.fixture(autouse=True)
def _reset_numpyro_validation():
    """Keep numpyro's validation setting from leaking between tests.

    In numpyro 0.21 the module-level ``_VALIDATION_ENABLED`` flag starts as True
    while ``Distribution``'s default ``validate_args`` is False, so leaving a
    ``numpyro.validation_enabled()`` block "restores" validation to *on* for
    every test that runs afterwards. Snapshot the real default and put it back.
    """
    default = Distribution._validate_args
    yield
    numpyro.enable_validation(default)
