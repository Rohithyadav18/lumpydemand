import numpy as np
import pytest

from lumpydemand.generate import Catalog, generate
from lumpydemand.study import Study


@pytest.fixture(scope="session")
def dataset() -> tuple[np.ndarray, Catalog]:
    return generate(seed=7)


@pytest.fixture(scope="session")
def study(dataset) -> Study:
    demand, catalog = dataset
    return Study(demand, catalog)
