import numpy as np
import scared

from scared_contrib import MultiDiscriminant
from scared_contrib.dummy import generate_dummy_ths

SEED = 0


def test_multi_discriminant(run_cpa_validation):
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    container = scared.Container(ths)

    discriminants_to_test = [scared.nanmax, scared.maxabs]
    multi_tool = MultiDiscriminant(*discriminants_to_test)

    sf = scared.attack_selection_function(
        lambda plaintext, guesses: plaintext[:, None, :] ^ guesses[None, :, None]
    )

    attack = scared.CPAAttack(
        selection_function=sf,
        model=scared.HammingWeight(),
        discriminant=multi_tool,
        convergence_step=100,
    )
    attack.run(container)

    assert attack.scores is not None
    assert attack.scores.shape == (256, 8)
    assert np.all(attack.scores == 1.0)

    assert len(multi_tool.scores) == len(discriminants_to_test)

    for func in discriminants_to_test:
        captured_matrix = multi_tool.scores[func]

        assert captured_matrix is not None
        assert captured_matrix.shape == (256, 8)
        assert np.any(
            captured_matrix != 1.0
        )  # Ensures it's the real mathematical result
