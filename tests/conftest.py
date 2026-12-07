from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cdtools.datasets import Ptycho2DDataset

from ptychoml.data.simulate import make_probe, simulate_cxi

WAVELENGTH = 1.24e-9
# Same tiny geometry as tests/test_simulate.py.
DETECTOR_GEOMETRY = {
    "distance": np.float32(0.112),
    "basis": np.array([[0.0, -1.2e-4], [-1.2e-4, 0.0], [0.0, 0.0]]),
    "corner": np.array([0.00592, 0.00618, 0.112]),
}
PROBE_SHAPE = (16, 16)
OBJ_SHAPE = (24, 24)
PADDING = 4


@pytest.fixture(scope="module")
def sim_dir(tmp_path_factory):
    """A folder in the processed-data layout holding one tiny simulated scan."""
    root = tmp_path_factory.mktemp("processed")
    torch.manual_seed(0)
    obj = torch.polar(1.0 - 0.3 * torch.rand(OBJ_SHAPE), torch.rand(OBJ_SHAPE))
    ref = SimpleNamespace(wavelength=WAVELENGTH, detector_geometry=DETECTOR_GEOMETRY)
    # Only the geometry read is stubbed; the simulated file is later read back with the real from_cxi.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Ptycho2DDataset, "from_cxi", lambda *args, **kwargs: ref)
        probe = make_probe(PROBE_SHAPE, 4.0)
        simulate_cxi(obj, root / "simulated" / "sim_00000.cxi", "geometry.cxi", probe=probe, step=4)
    return root


@pytest.fixture
def cxi(sim_dir):
    return sim_dir / "simulated" / "sim_00000.cxi"
