import numpy as np
import pytest
import scared


@pytest.fixture(scope="session")
def run_cpa_validation():
    """Global fixture to perform simple CPA execution for given container.

    Usage in tests:
        def test_something(run_cpa_validation):
            ...
            run_cpa_validation(container, target_key)
    """

    def _validate(container, target_key):
        sf = scared.attack_selection_function(
            lambda plaintext, guesses: plaintext[:, None, :] ^ guesses[None, :, None]
        )
        attack = scared.CPAAttack(
            selection_function=sf,
            model=scared.HammingWeight(),
            discriminant=scared.nanmax,
            convergence_step=100,
        )
        attack.run(container)

        assert attack.results is not None
        assert (np.nanargmax(attack.scores, axis=0) == target_key).all()

    return _validate
