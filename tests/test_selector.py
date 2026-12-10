import numpy as np
import scared

import scared_contrib

SEED = 1


def test_bin_var_selector():
    ths = scared_contrib.dummy.generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    def rsf(plaintext, key):
        return plaintext ^ key

    wrap_rsf = scared.reverse_selection_function(function=rsf)

    rev_mbv = scared_contrib.analysis.MBVReverse(
        selection_function=wrap_rsf,
        partitions=np.arange(64),
        model=scared.HammingWeight(),
    )

    rev_sel = scared_contrib.point_selectors.ReverseAttack(
        rev_mbv, scared.Container(ths, frame=slice(20, 35)), 1
    )
    rev_sel.process()

    assert rev_sel.points[0] == 25


def test_rcpa_selector():
    ths = scared_contrib.dummy.generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    def rsf(plaintext, key):
        return plaintext ^ key

    wrap_rsf = scared.reverse_selection_function(function=rsf)
    rcpa = scared.CPAReverse(selection_function=wrap_rsf, model=scared.HammingWeight())

    container = scared.Container(ths, frame=slice(20, 35))

    rcpa_sel = scared_contrib.point_selectors.ReverseAttack(rcpa, container, 1)
    rcpa_sel.process()

    assert rcpa_sel.points[0] == 25
