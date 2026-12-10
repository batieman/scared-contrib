from scared_contrib.dummy import generate_dummy_ths


def test_dummy_bytes_cover_full_range():
    ths = generate_dummy_ths(5000, 10, 2, mode="rand", seed=0)
    assert ths.plaintext.max() == 255
    assert ths.key.max() == 255
