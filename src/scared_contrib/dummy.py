from typing import Literal, Optional, Union

import numpy as np
import scared
from numpy.typing import NDArray


def generate_dummy_ths(
    num_traces: int,
    time_width: int,
    num_key_bytes: int,
    mode: Literal["same", "rand"] = "same",
    seed: Optional[Union[int, np.random.Generator]] = None,
) -> scared.traces.TraceHeaderSet:
    """Generate a TraceHeaderSet dataset featuring a synthetic cryptographic leakage."""

    generator: np.random.Generator = np.random.default_rng(seed=seed)
    samples: NDArray[np.float64] = generator.normal(size=(num_traces, time_width))

    plaintexts: NDArray[np.uint8] = generator.integers(
        0, 255, endpoint=True, dtype=np.uint8, size=(num_traces, num_key_bytes)
    )

    keys: NDArray[np.uint8]
    if mode == "same":
        static_key: NDArray[np.uint8] = generator.integers(
            0, 255, endpoint=True, dtype=np.uint8, size=(num_key_bytes)
        )
        keys = np.tile(static_key, [num_traces, 1])
    elif mode == "rand":
        keys = generator.integers(
            0, 255, endpoint=True, dtype=np.uint8, size=(num_traces, num_key_bytes)
        )
    else:
        raise ValueError(f"No mode: {mode}")

    ciphertexts: NDArray[np.uint8] = plaintexts ^ keys

    # Compute Hamming Weights for target intermediate states
    work: NDArray[np.int64] = scared.HammingWeight()(ciphertexts)

    # Inject simulated power/EM leakage trace values along the temporal center
    for i, model in enumerate(work.T):
        samples[:, time_width // 2 + i] += 0.45 * model

    ths: scared.traces.TraceHeaderSet = scared.traces.read_ths_from_ram(
        samples, key=keys, plaintext=plaintexts, ciphertext=ciphertexts
    )
    return ths
