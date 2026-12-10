import shutil
import uuid
import weakref
from pathlib import Path
from typing import Optional, Union

import numpy as np
import scared
from platformdirs import PlatformDirs

# Centralized management for cross-platform temporary file caching
dirs: PlatformDirs = PlatformDirs("ScaredContrib", "Barrett Tieman", ensure_exists=True)


def _unlink(path: Path) -> None:
    path.unlink(missing_ok=True)


class Shuffler:
    """A high-performance trace randomizer and sub-sampler.

    Shuffled traces are written to a temporary ETS file in the user cache
    directory. The file is removed by :meth:`cleanup`, when the shuffler is used
    as a context manager and the block exits, when the object is garbage
    collected, or at interpreter exit.
    """

    def __init__(
        self,
        ths: scared.traces.TraceHeaderSet,
        seed: Optional[Union[int, np.random.Generator]] = None,
    ) -> None:
        self.original_ths: scared.traces.TraceHeaderSet = ths
        self.generator: np.random.Generator = np.random.default_rng(seed=seed)
        self.filename: Optional[str] = None
        self.ths: Optional[scared.traces.TraceHeaderSet] = None
        self._finalizer: Optional[weakref.finalize] = None

    def shuffle(self, k: int = -1) -> None:
        if (k > len(self.original_ths)) or (k < 0):
            k = len(self.original_ths)

        self.cleanup()
        random_indexes: np.ndarray = self.generator.choice(
            np.arange(len(self.original_ths)), size=k, replace=False
        )

        self.filename = f"{uuid.uuid4()}.ets"
        ets_path: Path = dirs.user_cache_path / self.filename

        # Ensure the path is absolute and resolved
        ets_path = ets_path.resolve()

        # Remove the file even if the shuffler is never cleaned up explicitly
        self._finalizer = weakref.finalize(self, _unlink, ets_path)

        writer: scared.traces.ETSWriter = scared.traces.ETSWriter(str(ets_path))
        # Equivalent to '''writer.add_trace_header_set(ths)''' but slightly faster
        writer.write_samples(self.original_ths.samples[random_indexes])
        for key in self.original_ths.metadatas:
            writer.write_metadata(key, self.original_ths.metadatas[key][random_indexes])

        writer.close()

        self.ths = scared.traces.read_ths_from_ets_file(str(ets_path))

    def save(self, fname: Union[str, Path]) -> None:
        if not self.filename:
            raise ValueError("THS must be shuffled before it can be saved!")
        ets_path: Path = dirs.user_cache_path / self.filename
        shutil.copy(str(ets_path), fname)

    def cleanup(self) -> None:
        """Delete the temporary ETS file, if any."""
        if self._finalizer is not None:
            self._finalizer()  # runs at most once
            self._finalizer = None
        self.filename = None
        self.ths = None

    def __enter__(self) -> "Shuffler":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.cleanup()
