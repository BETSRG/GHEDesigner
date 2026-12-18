from math import log
from types import SimpleNamespace

from ghedesigner.constants import SEC_IN_HR, TWO_PI
from ghedesigner.enums import BHType, TimestepType
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.coordinates import rectangle
from ghedesigner.ghe.gfunction import calc_g_func_for_multiple_lengths
from ghedesigner.ghe.ground_heat_exchangers import GHE
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.output.manager import _get_loading_data
from ghedesigner.tests.test_base_case import GHEBaseTest
from ghedesigner.utilities import eskilson_log_times


class TestGHE(GHEBaseTest):
    def setUp(self):
        # Borehole dimensions
        # -------------------
        self.H = 100.0  # Borehole length (m)
        self.D = 2.0  # Borehole buried depth (m)
        self.dia = 0.140  # Borehole diameter
        self.B = 5.0  # Borehole spacing (m)

        # Pipe dimensions
        # ---------------
        # U-tubes
        d_out = 0.04216  # Pipe outer diameter (m)
        d_in = 0.03404  # Pipe inner diameter (m)
        s = 0.01856  # Inner-tube to inner-tube Shank spacing (m)
        # Coaxial
        # Inner pipe radii
        d_in_in = 44.2 / 1000.0
        d_in_out = 50.0 / 1000.0
        # Outer pipe radii
        d_out_in = 97.4 / 1000.0
        d_out_out = 110.0 / 1000.0
        # Pipe radii
        # Note: This convention is different from pygfunction

        epsilon = 1.0e-6  # Pipe roughness (m)

        # Thermal conductivities
        # ----------------------
        k_p = 0.4  # Pipe thermal conductivity (W/m.K)
        k_s = 2.0  # Ground thermal conductivity (W/m.K)
        k_g = 1.0  # Grout thermal conductivity (W/m.K)
        # Pipe thermal conductivity list for coaxial
        k_p_c = (0.4, 0.4)  # Inner and outer pipe thermal conductivity (W/m.K)

        # Volumetric heat capacities
        # --------------------------
        rho_cp_p = 1542000.0  # Pipe volumetric heat capacity (J/K.m3)
        rho_cp_s = 2343493.0  # Soil volumetric heat capacity (J/K.m3)
        rho_cp_g = 3901000.0  # Grout volumetric heat capacity (J/K.m3)

        # Thermal properties
        # ------------------
        # Pipe
        self.pipe_s = Pipe.init_single_u_tube(
            conductivity=k_p,
            rho_cp=rho_cp_p,
            inner_diameter=d_in,
            outer_diameter=d_out,
            shank_spacing=s,
            roughness=epsilon,
        )
        self.pipe_d = Pipe.init_double_u_tube_series(
            conductivity=k_p,
            rho_cp=rho_cp_p,
            inner_diameter=d_in,
            outer_diameter=d_out,
            shank_spacing=s,
            roughness=epsilon,
        )
        self.pipe_c = Pipe.init_coaxial(
            conductivity=k_p_c,
            rho_cp=rho_cp_p,
            inner_pipe_d_in=d_in_in,
            inner_pipe_d_out=d_in_out,
            outer_pipe_d_in=d_out_in,
            outer_pipe_d_out=d_out_out,
            roughness=epsilon,
        )

        # Soil
        ugt = 18.3  # Undisturbed ground temperature (degrees Celsius)
        self.soil = Soil(k_s, rho_cp_s, ugt)
        # Grout
        self.grout = Grout(k_g, rho_cp_g)

        # Coordinates
        nx = 12
        ny = 13
        self.coordinates = rectangle(nx, ny, self.B, self.B)

        # Compute a range of g-functions for interpolation
        self.log_time = eskilson_log_times()
        self.H_values = [24.0, 48.0, 96.0, 192.0, 384.0]
        self.bh_depth = 2.0

        # Inputs related to fluid
        # -----------------------
        v_flow_borehole = 0.5  # System volumetric flow rate (L/s)

        # -----------------------
        # Fluid properties
        self.fluid = Fluid(fluid_name="Water", percent=0.0)
        # System volumetric flow rate (L/s)
        self.v_flow_system = v_flow_borehole * float(nx * ny)
        # Total fluid mass flow rate per borehole (kg/s)
        self.m_flow_borehole = v_flow_borehole / 1000.0 * self.fluid.rho

        # Simulation start month and end month
        # --------------------------------
        # Simulation start month and end month
        # start_month = 1
        n_years = 20
        self.num_months = n_years * 12
        self.max_eft = 35
        self.min_eft = 5
        self.max_height = 384
        self.min_height = 24

        # Process loads from file
        self.hourly_extraction_ground_loads = self.get_atlanta_loads()

    def test_reported_temperatures_after_one_hour_heat_pulse(self):
        borehole = Borehole(borehole_height=self.H, burial_depth=self.D, borehole_radius=self.dia / 2)
        g_function = calc_g_func_for_multiple_lengths(
            self.B,
            [self.H],
            borehole.r_b,
            self.D,
            self.m_flow_borehole,
            BHType.SINGLEUTUBE,
            self.log_time,
            [(0.0, 0.0)],
            self.fluid,
            self.pipe_s,
            self.grout,
            self.soil,
        )
        pulse_watts = 5000.0
        self.hourly_extraction_ground_loads[:2] = [-pulse_watts, 0.0]
        ghe = GHE(
            0.5,
            self.B,
            BHType.SINGLEUTUBE,
            self.fluid,
            borehole,
            self.pipe_s,
            self.grout,
            self.soil,
            g_function,
            1,
            12,
            self.hourly_extraction_ground_loads,
        )
        ghe.simulate(TimestepType.HOURLY)

        g, g_bhw = ghe.grab_g_function(self.B / self.H)
        t1 = log(SEC_IN_HR / ghe.sts_response.t_s)
        t2 = log(2 * SEC_IN_HR / ghe.sts_response.t_s)
        scale = pulse_watts / (self.H * TWO_PI * self.soil.k)
        fluid_offset = pulse_watts * (
            ghe.bhe.calc_effective_borehole_resistance() / self.H - 1 / (2 * self.m_flow_borehole * self.fluid.cp)
        )

        # Each timestep has a before and an after row in TimeDependentValues.csv.
        header, pulse_start, pulse_end, recovery_start, recovery_end = _get_loading_data(ghe, "GHE")[:5]
        fluid_column = header.index("GHE: Exiting Fluid Temperature [C]")
        wall_column = header.index("GHE: Borehole Wall Temperature [C]")
        for column in (wall_column, fluid_column):
            self.assertEqual(pulse_start[column], self.soil.ugt)
            self.assertEqual(recovery_start[column], pulse_end[column])

        self.assertAlmostEqual(pulse_end[fluid_column], self.soil.ugt + scale * g(t1) + fluid_offset)
        self.assertAlmostEqual(recovery_end[fluid_column], self.soil.ugt + scale * (g(t2) - g(t1)))
        self.assertAlmostEqual(pulse_end[wall_column], self.soil.ugt + scale * g_bhw(t1))
        self.assertAlmostEqual(recovery_end[wall_column], self.soil.ugt + scale * (g_bhw(t2) - g_bhw(t1)))

    def test_single_u_tube(self):
        # Define a borehole
        borehole = Borehole(borehole_height=self.H, burial_depth=self.D, borehole_radius=self.dia / 2.0)

        # Initialize GHE object
        g_function = calc_g_func_for_multiple_lengths(
            self.B,
            self.H_values,
            self.dia / 2.0,
            self.bh_depth,
            self.m_flow_borehole,
            BHType.SINGLEUTUBE,
            self.log_time,
            self.coordinates,
            self.fluid,
            self.pipe_s,
            self.grout,
            self.soil,
        )

        # Initialize the GHE object
        ghe = GHE(
            self.v_flow_system,
            self.B,
            BHType.SINGLEUTUBE,
            self.fluid,
            borehole,
            self.pipe_s,
            self.grout,
            self.soil,
            g_function,
            1,
            self.num_months,
            self.hourly_extraction_ground_loads,
        )

        max_hp_eft, min_hp_eft = ghe.simulate(method=TimestepType.HYBRID)

        self.assert_value_matches_any(
            max_hp_eft,
            [38.6, 38.9994161542698],
            delta=0.1,
            label="single-u max HP EFT",
        )
        self.assertAlmostEqual(16.74, min_hp_eft, delta=0.1)

        ghe.size(TimestepType.HYBRID, self.max_height, self.min_height, self.max_eft, self.min_eft)

        self.assertEqual(156, ghe.nbh)
        self.assert_value_matches_any(
            ghe.bhe.borehole.H,
            [127.960436],
            delta=0.1,
            label="single-u sized borehole height",
        )

    def test_double_u_tube(self):
        # Define a borehole
        borehole = Borehole(borehole_height=self.H, burial_depth=self.D, borehole_radius=self.dia / 2.0)

        # Initialize GHE object
        g_function = calc_g_func_for_multiple_lengths(
            self.B,
            self.H_values,
            self.dia / 2.0,
            self.bh_depth,
            self.m_flow_borehole,
            BHType.DOUBLEUTUBEPARALLEL,
            self.log_time,
            self.coordinates,
            self.fluid,
            self.pipe_d,
            self.grout,
            self.soil,
        )

        # Initialize the GHE object
        ghe = GHE(
            self.v_flow_system,
            self.B,
            BHType.DOUBLEUTUBEPARALLEL,
            self.fluid,
            borehole,
            self.pipe_d,
            self.grout,
            self.soil,
            g_function,
            1,
            self.num_months,
            self.hourly_extraction_ground_loads,
        )

        schedule = ghe.hybrid_load
        self.assertIs(schedule.bhe, ghe.bhe)
        self.assertIs(schedule.sts_response, ghe.sts_response)
        max_hp_eft, min_hp_eft = ghe.simulate(method=TimestepType.HYBRID)

        self.assert_value_matches_any(
            max_hp_eft,
            [37.49966],
            delta=0.1,
            label="double-u max HP EFT",
        )
        self.assertAlmostEqual(17.07, min_hp_eft, delta=0.1)

        ghe.size(TimestepType.HYBRID, self.max_height, self.min_height, self.max_eft, self.min_eft)

        self.assertIs(ghe.hybrid_load, schedule)
        self.assertEqual(156, ghe.nbh)
        self.assert_value_matches_any(
            ghe.bhe.borehole.H,
            [118.877397],
            delta=0.1,
            label="double-u sized borehole height",
        )

    def test_sized_results_describe_the_selected_height(self):
        # Small loads need only the minimum height, a bound the root solver evaluates before the maximum.
        loads = [0.002 * load for load in self.hourly_extraction_ground_loads]
        for bh_type, pipe in (
            (BHType.SINGLEUTUBE, self.pipe_s),
            (BHType.DOUBLEUTUBESERIES, self.pipe_d),
            (BHType.COAXIAL, self.pipe_c),
        ):
            with self.subTest(bh_type=bh_type):
                borehole = Borehole(borehole_height=self.H, burial_depth=self.D, borehole_radius=self.dia / 2.0)
                g_function = calc_g_func_for_multiple_lengths(
                    self.B,
                    self.H_values,
                    self.dia / 2.0,
                    self.bh_depth,
                    self.m_flow_borehole,
                    bh_type,
                    self.log_time,
                    self.coordinates,
                    self.fluid,
                    pipe,
                    self.grout,
                    self.soil,
                )
                ghe = GHE(
                    self.v_flow_system,
                    self.B,
                    bh_type,
                    self.fluid,
                    borehole,
                    pipe,
                    self.grout,
                    self.soil,
                    g_function,
                    1,
                    self.num_months,
                    loads,
                )

                ghe.size(TimestepType.HYBRID, self.max_height, self.min_height, self.max_eft, self.min_eft)

                self.assertEqual(self.min_height, ghe.bhe.borehole.H)
                # The IDF export reads the equivalent single U-tube's length.
                self.assertEqual(self.min_height, ghe.bhe.to_single().borehole.H)
                reported = (list(ghe.hp_eft), list(ghe.dTb), ghe.sts_response.t_s)
                ghe.simulate(method=TimestepType.HYBRID)
                self.assertEqual(reported, (list(ghe.hp_eft), list(ghe.dTb), ghe.sts_response.t_s))

    def test_coaxial_tube(self):
        # Define a borehole
        borehole = Borehole(borehole_height=self.H, burial_depth=self.D, borehole_radius=self.dia / 2.0)

        # Initialize GHE object
        g_function = calc_g_func_for_multiple_lengths(
            self.B,
            self.H_values,
            self.dia / 2.0,
            self.bh_depth,
            self.m_flow_borehole,
            BHType.COAXIAL,
            self.log_time,
            self.coordinates,
            self.fluid,
            self.pipe_c,
            self.grout,
            self.soil,
        )

        # Re-Initialize the GHE object
        ghe = GHE(
            self.v_flow_system,
            self.B,
            BHType.COAXIAL,
            self.fluid,
            borehole,
            self.pipe_c,
            self.grout,
            self.soil,
            g_function,
            1,
            self.num_months,
            self.hourly_extraction_ground_loads,
        )

        max_hp_eft, min_hp_eft = ghe.simulate(method=TimestepType.HYBRID)

        # The 110 mm coaxial pipe fits inside the drilled 140 mm borehole.
        # Reference fluid and wall responses from the radial model at that radius.
        fluid_g, wall_g = ghe.grab_g_function(self.B / self.H)
        ts = self.H**2 / (9 * self.soil.alpha)
        for hours, fluid, wall in ((120 / SEC_IN_HR, -1.511948, 0.000207), (66.6, 2.242630, 2.251905)):
            log_time = log(hours * SEC_IN_HR / ts)
            self.assertAlmostEqual(float(fluid_g(log_time)), fluid, delta=1e-5)
            self.assertAlmostEqual(float(wall_g(log_time)), wall, delta=1e-5)

        self.assert_value_matches_any(
            max_hp_eft,
            [37.711339],
            delta=0.1,
            label="coaxial max HP EFT",
        )
        self.assertAlmostEqual(17.15, min_hp_eft, delta=0.1)

        ghe.size(TimestepType.HYBRID, self.max_height, self.min_height, self.max_eft, self.min_eft)

        self.assertEqual(156, ghe.nbh)
        self.assert_value_matches_any(
            ghe.bhe.borehole.H,
            [120.843011],
            delta=0.1,
            label="coaxial sized borehole height",
        )


def test_time_dependent_values_report_each_applied_load():
    borehole = SimpleNamespace(H=100.0)
    ghe = SimpleNamespace(
        times=[1.0, 2.0, 3.0],
        dTb=[0.5, 0.75, 0.25],
        hp_eft=[20.0, 21.0, 19.0],
        loading=[3000.0, -1000.0, 2000.0],
        nbh=2,
        bhe=SimpleNamespace(borehole=borehole, soil=SimpleNamespace(ugt=10.0)),
    )

    _, *rows = _get_loading_data(ghe, "GHE")

    # Before and after rows alternate; the solver applies loading[i] during the step ending at times[i].
    assert [row[2] for row in rows] == [3000.0, -1000.0, -1000.0, 2000.0, 2000.0, 0]
    assert [row[3] for row in rows] == [15.0, -5.0, -5.0, 10.0, 10.0, 0]
    assert [row[4] for row in rows[::2]] == [10.0, 10.5, 10.75]
