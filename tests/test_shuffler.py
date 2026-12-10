import gc

import numpy as np

from scared_contrib import Shuffler
from scared_contrib.dummy import generate_dummy_ths

SEED = 1


def test_shuffler_randomness():
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    s = Shuffler(ths)

    s.shuffle(1000)

    assert (
        np.count_nonzero((s.ths.plaintext != ths.plaintext).all(axis=-1)) > 0.75 * 1000
    )


def test_shuffler_determinism():
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    assert ths is not None

    s1 = Shuffler(ths, seed=0)
    s2 = Shuffler(ths, seed=0)

    s1.shuffle(1000)
    s2.shuffle(1000)

    assert np.array_equal(s1.ths.samples, s2.ths.samples)


def _cache_file(s):
    from scared_contrib.shuffler import dirs

    return dirs.user_cache_path / s.filename


def test_shuffler_context_manager_removes_file():
    ths = generate_dummy_ths(100, 10, 2, seed=SEED)
    with Shuffler(ths, seed=0) as s:
        s.shuffle()
        path = _cache_file(s)
        assert path.exists()
    assert not path.exists()
    assert s.filename is None


def test_shuffler_reshuffle_and_gc_remove_files():
    ths = generate_dummy_ths(100, 10, 2, seed=SEED)
    s = Shuffler(ths, seed=0)
    s.shuffle()
    first = _cache_file(s)
    s.shuffle()
    second = _cache_file(s)
    assert not first.exists()
    assert second.exists()

    del s
    gc.collect()
    assert not second.exists()
