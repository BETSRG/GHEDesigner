from dataclasses import FrozenInstanceError
from math import isfinite, log, pi
from unittest.mock import Mock, patch

import pytest

from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.double_u_borehole import DoubleUTube
from ghedesigner.ghe.boreholes.equivalent_single_u_tube import EquivalentSingleUTube
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.tests.test_base_case import GHEBaseTest


def test_equivalent_geometry_is_fixed():
    fluid_area = 2 * pi * 0.015**2
    pipe_area = 2 * pi * 0.020**2 - fluid_area
    geometry = EquivalentSingleUTube.from_volumes(0.070, fluid_area, pipe_area)
    assert geometry.r_in == pytest.approx(0.015)
    assert geometry.r_out == pytest.approx(0.020)
    assert geometry.borehole_radius == pytest.approx(0.070)
    assert geometry.shank_spacing == pytest.approx(0.020)
    for name in ("r_in", "r_out", "borehole_radius", "shank_spacing"):
        with pytest.raises(FrozenInstanceError):
            setattr(geometry, name, 0.0)


def test_failed_grout_trial_does_not_rebuild_discarded_model():
    tube = Mock(spec=SingleUTube)
    tube.grout = Grout(1.0, 3901000)
    tube.calc_effective_borehole_resistance.side_effect = ValueError("Invalid trial")
    with pytest.raises(ValueError, match="Invalid trial"):
        EquivalentSingleUTube._fit_grout(tube, target_resistance=0.1)
    tube.init_bhr_borehole.assert_called_once_with()


class TestEquivalentPipes(GHEBaseTest):
    def test_equiv_pipes_coaxial_to_single_u_tube(self):
        # Pipe dimensions
        # Inner pipe radii
        r_in_in = 44.2 / 1000.0 / 2.0
        r_in_out = 50.0 / 1000.0 / 2.0
        # Outer pipe radii
        r_out_in = 97.4 / 1000.0 / 2.0
        r_out_out = 110.0 / 1000.0 / 2.0
        # Pipe radii
        # Note: This convention is different from pygfunction
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Pipe
        k_pipe_inner = 0.4  # Inner pipe thermal conductivity (W/m.K)
        k_pipe_outer = 0.4  # Outer pipe thermal conductivity (W/m.K)
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        pipe = Pipe.init_coaxial(
            (k_pipe_inner, k_pipe_outer), rho_cp_p, r_in_in * 2, r_in_out * 2, r_out_in * 2, r_out_out * 2, epsilon
        )

        # Soil
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)

        # Grout
        k_g = 1.0  # Grout thermal conductivity (W/m.K)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)
        grout = Grout(k_g, rho_cp_g)

        # Fluid properties
        fluid = Fluid(fluid_name="Water", percent=0.0)
        v_flow_borehole = 0.8  # Volumetric flow rate per borehole (L/s)
        # Total fluid mass flow rate per borehole (kg/s)
        m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho

        # Define a borehole
        h = 100.0  # Borehole length (m)
        d = 2.0  # Borehole buried depth (m)
        dia = 140.0 / 1000.0  # Borehole diameter
        borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)

        # borehole heat exchanger
        coaxial = CoaxialPipe(m_flow_borehole, fluid, borehole, pipe, grout, soil)

        var = "Intermediate variables"
        self.log(var)
        self.log(len(var) * "-")
        v_fluid, v_pipe = coaxial.concentric_tube_volumes()
        self.log(f"Fluid volume per meter (m^2): {v_fluid:0.8f}")
        self.log(f"Pipe volume per meter (m^2): {v_pipe:0.8f}")
        self.log("\n")

        model = coaxial.bhr_borehole
        with patch.object(model, "calc_pipe_cond_resist", wraps=model.calc_pipe_cond_resist) as pipe_resistance:
            single_u_tube = coaxial.to_single()
        pipe_resistance.assert_called_once_with()

        val = "Single U-tube equivalent parameters"
        self.log("\n" + val + "\n" + len(val) * "-")
        self.log(
            f"Fluid volumetric flow rate (L/s): {single_u_tube.m_flow_borehole * 1000.0 / single_u_tube.fluid.rho:0.8f}"
        )

        self.log(f"Shank spacing (m): {single_u_tube.pipe.s:0.8f}")
        self.log(f"Pipe thermal conductivity (W/m.K): {single_u_tube.pipe.k:0.8f}")
        self.log(f"Grout thermal conductivity (W/m.K): {single_u_tube.grout.k:0.8f}")

        rb = single_u_tube.calc_effective_borehole_resistance()
        self.log(f"Effective borehole resistance (m.K/W): {rb:0.8f}")

        self.log(single_u_tube.as_dict())

        # The equivalent single U-tube must reproduce the coaxial exchanger's effective
        # borehole resistance, with physically sensible conductivities.
        self.assertAlmostEqual(rb, coaxial.calc_effective_borehole_resistance(), delta=1e-6)
        outward_resistance = coaxial.bhr_borehole.calc_fluid_pipe_resist(m_flow_borehole, soil.ugt)
        self.assertAlmostEqual(single_u_tube.calc_fluid_pipe_resistance(), outward_resistance, delta=1e-6)
        self.assertGreater(single_u_tube.grout.k, 0.1)
        self.assertGreater(single_u_tube.pipe.k, 0.1)

    def test_equiv_pipes_double_to_single_u_tube(self):
        # Borehole dimensions
        h = 100.0  # Borehole length (m)
        d = 2.0  # Borehole buried depth (m)
        dia = 140.0 / 1000.0  # Borehole diameter

        # Pipe dimensions
        d_out = 0.04216  # Pipe outer diameter (m)
        d_in = 0.03404  # Pipe inner diameter (m)
        s = 0.01856  # Inner-tube to inner-tube Shank spacing (m)
        epsilon = 1.0e-6  # Pipe roughness (m)

        # Thermal conductivities
        k_p = 0.4  # Pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)

        # Volumetric heat capacities
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Pipe positions
        # Double U-tube [(x_in, y_in), (x_out, y_out), (x_in, y_in), (x_out, y_out)]

        # Thermal properties
        # Pipe
        pipe = Pipe.init_double_u_tube_parallel(k_p, rho_cp_p, d_in, d_out, s, epsilon)
        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        grout = Grout(k_g, rho_cp_g)

        # Fluid properties
        fluid = Fluid(fluid_name="Water", percent=0.0)
        v_flow_borehole = 0.5  # Volumetric flow rate per borehole (L/s)
        # Total fluid mass flow rate per borehole (kg/s)
        m_flow_borehole = v_flow_borehole / 1000.0 * fluid.rho

        # Define a borehole
        borehole = Borehole(borehole_height=h, burial_depth=d, borehole_radius=dia / 2.0)

        # Double U-tube defaults to parallel
        double_u_tube = DoubleUTube(m_flow_borehole, fluid, borehole, pipe, grout, soil)

        val = "Intermediate variables"
        self.log(val + "\n" + len(val) * "-")
        # Intermediate variables
        v_fluid, v_pipe = double_u_tube.u_tube_volumes()
        self.log(f"Fluid volume per meter (m^2): {v_fluid:0.8f}")
        self.log(f"Pipe volume per meter (m^2): {v_pipe:0.8f}")

        single_u_tube = double_u_tube.to_single()
        val = "Single U-tube equivalent parameters"
        self.log("\n" + val + "\n" + len(val) * "-")
        self.log(
            f"Fluid volumetric flow rate (L/s): {single_u_tube.m_flow_borehole * 1000.0 / single_u_tube.fluid.rho:0.8f}"
        )

        self.log(f"Shank spacing (m): {single_u_tube.pipe.s:0.8f}")
        self.log(f"Pipe thermal conductivity (W/m.K): {single_u_tube.pipe.k:0.8f}")
        self.log(f"Grout thermal conductivity (W/m.K): {single_u_tube.grout.k:0.8f}")

        rb = single_u_tube.calc_effective_borehole_resistance()
        self.log(f"Effective borehole resistance (m.K/W): {rb:0.8f}")

        self.log(single_u_tube.as_dict())

        # The equivalent single U-tube must reproduce the double U-tube's effective
        # borehole resistance, with physically sensible conductivities.
        self.assertAlmostEqual(rb, double_u_tube.calc_effective_borehole_resistance(), delta=1e-6)
        self.assertGreater(single_u_tube.grout.k, 0.1)
        self.assertGreater(single_u_tube.pipe.k, 0.1)

        for grout_k in (4.0, 5.0):
            with self.subTest(grout_k=grout_k):
                source = DoubleUTube(m_flow_borehole, fluid, borehole, pipe, Grout(grout_k, rho_cp_g), soil)
                equivalent = source.to_single()
                # Rebuild from the fitted materials and check both resistance targets.
                equivalent.init_bhr_borehole()
                fitted_rb = equivalent.calc_effective_borehole_resistance()
                self.assertAlmostEqual(fitted_rb, source.calc_effective_borehole_resistance(), delta=1e-6)
                self.assertAlmostEqual(equivalent.calc_fluid_pipe_resistance(), source.R_fp, delta=1e-6)
                self.assertGreater(equivalent.grout.k, 7.0)
                self.assertEqual(source.grout.k, grout_k)
                response = source.compute_sts_response(final_time=3600)
                self.assertAlmostEqual(response.lntts[-1], log(3600 / response.t_s))
                self.assertTrue(all(isfinite(value) for value in response.g))

        source = DoubleUTube(m_flow_borehole, fluid, borehole, pipe, Grout(6.0, rho_cp_g), soil)
        original_model = source.bhr_borehole
        with pytest.raises(
            ValueError, match=r"Cannot bracket the equivalent grout conductivity.*source grout conductivity 6 "
        ):
            source.to_single()
        self.assertIs(source.bhr_borehole, original_model)
        self.assertEqual(source.grout.k, 6.0)
        self.assertEqual(source.pipe.k, k_p)
        response = source.compute_sts_response(final_time=3600)
        self.assertTrue(all(isfinite(value) for value in response.g))
        self.assertTrue(all(isfinite(value) for value in response.g_bhw))
