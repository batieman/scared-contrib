import numpy as np
import scared

from scared_contrib.dummy import generate_dummy_ths

SEED = 1


def test_cpa(run_cpa_validation):
    """Test standard CPA execution using the global fixture."""
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    container = scared.Container(ths)

    # Run the global validator fixture
    run_cpa_validation(container, ths.key[0])


def test_cpa_alt():
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    container = scared.Container(ths)

    class CPAAttackAlt(
        scared.BaseAttack, scared.distinguishers.CPAAlternativeDistinguisherMixin
    ):
        pass

    sf = scared.attack_selection_function(
        lambda plaintext, guesses: plaintext[:, None, :] ^ guesses[None, :, None]
    )
    attack = CPAAttackAlt(
        selection_function=sf,
        model=scared.HammingWeight(),
        discriminant=scared.nanmax,
        convergence_step=500,
    )

    attack.run(container)

    assert attack.results is not None

    assert (np.nanargmax(attack.scores, axis=0) == ths.key[0]).all()
