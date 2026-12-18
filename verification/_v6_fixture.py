"""Share one Git-verified V6 import across test classes in the same interpreter."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .study_lattice_mfdco import archived_workflow


@lru_cache(maxsize=1)
def micro_fixture():
    with TemporaryDirectory() as folder:
        return archived_workflow(Path(folder))[0]
