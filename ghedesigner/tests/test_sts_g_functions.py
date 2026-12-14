"""Short-time-step g-functions from pygsts, for each borehole heat exchanger's own geometry.

Every borehole type passes its native geometry (single U-tube, double U-tube, coaxial) to
pygsts with its own R_b* and convective resistance; no equivalent single U-tube is built.
"""

from math import pi

import numpy as np
import pygsts
import pytest

from ghedesigner.enums import BHType
from ghedesigner.ghe.boreholes.base import _FixedResistance
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil

FLUID = Fluid(fluid_name="Water", percent=0.0)
SOIL = Soil(2.0, 2343493.0, 18.3)
RHO_CP_GROUT = 3901000.0
U_TUBE = (0.4, 1542000.0, 0.03404, 0.04216, 0.01856, 1.0e-6)  # k, rho_cp, d_in, d_out, s, roughness
PIPES = {
    BHType.SINGLEUTUBE: Pipe.init_single_u_tube(*U_TUBE),
    BHType.DOUBLEUTUBEPARALLEL: Pipe.init_double_u_tube_parallel(*U_TUBE),
    BHType.DOUBLEUTUBESERIES: Pipe.init_double_u_tube_series(*U_TUBE),
    BHType.COAXIAL: Pipe.init_coaxial((0.4, 0.4), 1542000.0, 0.0442, 0.050, 0.0974, 0.110, 1.0e-6),
}
EXPECTED_PIPE = {
    BHType.SINGLEUTUBE: "SingleUTube",
    BHType.DOUBLEUTUBEPARALLEL: "DoubleUTube",
    BHType.DOUBLEUTUBESERIES: "DoubleUTube",
    BHType.COAXIAL: "Coaxial",
}


def _bhe(bhe_type, grout_k=1.0):
    borehole = Borehole(borehole_height=100.0, burial_depth=2.0, borehole_radius=0.07)
    m_flow = 0.5 / 1000.0 * FLUID.rho
    return get_bhe_object(bhe_type, m_flow, FLUID, borehole, PIPES[bhe_type], Grout(grout_k, RHO_CP_GROUT), SOIL)


@pytest.mark.parametrize("bhe_type", list(PIPES), ids=lambda t: t.name)
def test_native_geometry_is_passed_to_pygsts(bhe_type):
    bhe = _bhe(bhe_type)
    exchanger = bhe.as_bhtypes()
    assert type(exchanger.pipe).__name__ == EXPECTED_PIPE[bhe_type]
    assert exchanger.borehole.radius_m == pytest.approx(0.07)  # the real borehole, never enlarged
    if bhe_type == BHType.DOUBLEUTUBESERIES:
        assert exchanger.pipe.flow == "series"


@pytest.mark.parametrize("bhe_type", list(PIPES), ids=lambda t: t.name)
def test_fluid_and_borehole_wall_responses(bhe_type):
    bhe = _bhe(bhe_type)
    lntts, g = bhe.calc_sts_g_functions()
    assert lntts.size == bhe.g_bhw.size == 30
    assert lntts[0] == pytest.approx(np.log(120.0 / bhe.t_s))  # the end of the first 2 minute step
    # The fluid response subtracts R_b*: negative at first, bounded by -2 pi k R_b* (Brussieux & Bernier 2018).
    assert -2 * pi * SOIL.k * bhe.calc_effective_borehole_resistance() < g[0] < 0
    # The wall response starts at zero and closes on the fluid response as the borehole interior reaches steady
    # state (Mitchell 2019); with this 1 W/m.K grout the gap is still under 0.01 at the end of the range (67 h).
    assert bhe.g_bhw[0] == pytest.approx(0.0, abs=1e-3)
    gap = bhe.g_bhw - g
    assert np.all(gap > 0)
    assert np.all(np.diff(gap[-10:]) < 0)
    assert gap[-1] < 0.02


@pytest.mark.parametrize("bhe_type", list(PIPES), ids=lambda t: t.name)
def test_the_sts_uses_the_heat_exchangers_own_resistances(bhe_type):
    """The STS is pygsts' Xu & Spitler model with this heat exchanger's R_b* and convective resistance."""
    bhe = _bhe(bhe_type)
    _, g = bhe.calc_sts_g_functions()
    lntts, g_direct = pygsts.sts_g_function(
        bhe.as_bhtypes(),
        FLUID.scp_fluid,
        bhe.m_flow_borehole,
        fluid_temperature_c=FLUID.temperature,
        solver=pygsts.xu_spitler.FiniteVolume(time_step_s=120.0, final_time_s=3600.0),
        resistance=_FixedResistance(bhe.calc_effective_borehole_resistance(), bhe.calc_sts_convective_resistance()),
    )
    assert lntts[0] == pytest.approx(bhe.lntts[0])
    assert g_direct[0] == pytest.approx(g[0], abs=1e-12)


def test_high_conductivity_grout_needs_no_equivalent_tube():
    """A double U-tube in 6 W/m.K grout had no equivalent single U-tube; pygsts takes it as it is."""
    bhe = _bhe(BHType.DOUBLEUTUBEPARALLEL, grout_k=6.0)
    _, g = bhe.calc_sts_g_functions()
    assert np.all(np.isfinite(g))
    assert np.all(np.diff(g) > 0)
