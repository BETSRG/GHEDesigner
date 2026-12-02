from math import ceil
from typing import cast

import numpy as np
from pygfunction.boreholes import Borehole
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve

from ghedesigner.constants import SEC_IN_HR, TWO_PI, VERSION
from ghedesigner.enums import BHType, TimestepType
from ghedesigner.ghe.boreholes.factory import get_bhe_object
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.gfunction import GFunction, calc_g_func_for_multiple_lengths
from ghedesigner.ghe.ground_loads import HybridLoad
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Grout, Soil
from ghedesigner.utilities import combine_sts_lts, solve_root


class GHE:
    def __init__(
        self,
        v_flow_system: float,
        b_spacing: float,
        bhe_type: BHType,
        fluid,
        borehole: Borehole,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
        g_function: GFunction,
        start_month: int,
        end_month: int,
        hourly_extraction_ground_loads: list,
        field_type="N/A",
        field_specifier="N/A",
    ) -> None:
        self.field_type = field_type
        self.fieldSpecifier = field_specifier
        self.v_flow_system = v_flow_system
        self.b_spacing = b_spacing
        self.nbh = len(g_function.bore_locations)
        self.v_flow_borehole = self.v_flow_system / self.nbh
        m_flow_borehole = self.v_flow_borehole / 1000.0 * fluid.rho
        self.m_flow_borehole = m_flow_borehole

        # Borehole Heat Exchanger
        self.bhe_type = bhe_type
        self.bhe = get_bhe_object(bhe_type, m_flow_borehole, fluid, borehole, pipe, grout, soil)

        # Equivalent borehole Heat Exchanger
        self.bhe_eq = self.bhe.to_single()

        # Radial numerical short time step (helical coils use an external g-function covering short times instead)
        if not self.is_helical:
            self.bhe_eq.calc_sts_g_functions()

        # gFunction object
        self.gFunction = g_function

        if len(hourly_extraction_ground_loads) != 0:
            # Additional simulation parameters
            self.start_month = start_month
            self.end_month = end_month

            # Hourly ground extraction loads
            # Building cooling is negative, building heating is positive
            self.hourly_extraction_ground_loads = hourly_extraction_ground_loads
            self.times: np.ndarray = np.empty((0,), dtype=np.float64)
            self.loading: np.ndarray | None = None

            # The hybrid time step load is built from the radial numerical STS model, which helical coils do not
            # have; helical coils are only simulated hourly.
            self.hybrid_load: HybridLoad | None = None
            if not self.is_helical:
                sts_model = cast(SingleUTube, self.bhe_eq)
                self.hybrid_load = HybridLoad(
                    self.hourly_extraction_ground_loads, sts_model, sts_model, start_month, end_month
                )

            # List of heat pump exiting fluid temperatures
            self.hp_eft: list[float] = []
            # list of change in borehole wall temperatures
            self.dTb: list[float] = []

        # Absolute temperature series from the most recent simulation
        self.tg_series: np.ndarray = np.empty((0,), dtype=np.float64)
        self.tb_series: np.ndarray = np.empty((0,), dtype=np.float64)
        self.tf_mean_series: np.ndarray = np.empty((0,), dtype=np.float64)

    def as_dict(self) -> dict:
        output = {
            "title": f"GHEDesigner GHE Output - Version {VERSION}",
            "number_of_boreholes": len(self.gFunction.bore_locations),
            "borehole_depth": {"value": self.bhe.borehole.H, "units": "m"},
            "borehole_spacing": {"value": self.b_spacing, "units": "m"},
            "borehole_heat_exchanger": self.bhe.as_dict(),
            "equivalent_borehole_heat_exchanger": self.bhe_eq.as_dict(),
        }
        return output

    @property
    def is_helical(self) -> bool:
        return self.bhe_type == BHType.HELICAL

    def _grab_helical_g_function(self) -> tuple[interp1d, interp1d]:
        # Helical coils carry one g-function (the external single-coil curve, plus any field interaction) for their
        # fixed active length. It already applies to the real coil, so no radius correction or STS stitching is done.
        if len(self.gFunction.g_lts) != 1:
            raise ValueError("Helical coils require exactly one g-function, computed for their fixed active length")
        (height, g_values) = next(iter(self.gFunction.g_lts.items()))
        if abs(float(height) - self.bhe.borehole.H) > 1.0e-6 * max(1.0, float(height)):
            raise ValueError(
                f"Helical g-function length {float(height):.4f} m does not match the active length "
                f"{self.bhe.borehole.H:.4f} m; helical coil lengths are fixed."
            )
        g = interp1d(np.asarray(self.gFunction.log_time, dtype=float), np.asarray(g_values, dtype=float))
        return g, g

    def _check_helical_g_range(self, time_hours: np.ndarray) -> None:
        # The external g-function must span from one time step to the end of the simulation; never extrapolate it.
        ts = self.bhe_eq.t_s
        dt_min = float(np.min(np.diff(np.hstack((0.0, time_hours)))))
        needed_min = np.log(dt_min * SEC_IN_HR / ts)
        needed_max = np.log(float(time_hours[-1]) * SEC_IN_HR / ts)
        log_time = np.asarray(self.gFunction.log_time, dtype=float)
        tol = 1.0e-9
        if log_time[0] > needed_min + tol or log_time[-1] < needed_max - tol:
            raise ValueError(
                f"The helical g-function covers ln(t/ts) from {log_time[0]:.3f} to {log_time[-1]:.3f}, but this "
                f"simulation needs {needed_min:.3f} (first time step) to {needed_max:.3f} (end of simulation), "
                f"with ts = {ts:.4g} s. Extend the g-function data."
            )

    def grab_g_function(self, b_over_h):
        if self.is_helical:
            return self._grab_helical_g_function()

        # interpolate for the Long time step g-function
        g_function, rb_value, _, _ = self.gFunction.g_function_interpolation(b_over_h)
        # correct the long time step for borehole radius
        g_function_corrected = self.gFunction.borehole_radius_correction(g_function, rb_value, self.bhe.borehole.r_b)
        # Don't Update the HybridLoad (its dependent on the STS) because
        # it doesn't change the results much, and it slows things down a lot
        # combine the short and long time step g-function
        g = combine_sts_lts(
            self.gFunction.log_time,
            g_function_corrected,
            self.bhe_eq.lntts.tolist(),
            self.bhe_eq.g.tolist(),
        )

        g_bhw = combine_sts_lts(
            self.gFunction.log_time,
            g_function_corrected,
            self.bhe_eq.lntts.tolist(),
            self.bhe_eq.g_bhw.tolist(),
        )

        return g, g_bhw

    def cost(self, max_eft: float, min_eft: float, design_max_eft: float, design_min_eft: float):
        delta_t_max = max_eft - design_max_eft
        delta_t_min = design_min_eft - min_eft
        t_excess = max(delta_t_max, delta_t_min)
        return t_excess

    def _simulate_detailed(self, q_dot: np.ndarray, time_values: np.ndarray, g: interp1d):
        # Perform a detailed simulation based on a numpy array of heat rejection
        # rates, Q_dot (Watts) where each load is applied at the time_value
        # (seconds). The g-function can interpolate.
        # Source: Chapter 2 of Advances in Ground Source Heat Pumps

        n = q_dot.size

        # Convert the total load applied to the field to the average over
        # borehole wall rejection rate
        # At time t=0, make the heat rejection rate 0.
        q_dot_b = np.hstack((0.0, q_dot / float(self.nbh)))
        time_values = np.hstack((0.0, time_values))

        q_dot_b_dt = np.hstack(q_dot_b[1:] - q_dot_b[:-1])

        ts = self.bhe_eq.t_s  # (-)
        two_pi_k = TWO_PI * self.bhe.soil.k  # (W/m.K)
        h = self.bhe.borehole.H  # (meters)
        # Undisturbed ground temperature at each step (Celsius). Constant unless an hourly profile is given.
        tg = self.bhe.soil.ugt_at_hours(time_values[1:])
        rb = self.bhe.calc_effective_borehole_resistance()  # (m.K/W)
        m_dot = self.bhe.m_flow_borehole  # (kg/s)
        cp = self.bhe.fluid.cp  # (J/kg.s)

        scaled_dq = q_dot_b_dt / h / two_pi_k
        step_sizes = np.diff(time_values)
        if n > 1 and np.allclose(step_sizes, step_sizes[0], rtol=0.0, atol=1e-9):
            # Constant time step (e.g. hourly): the superposition sum is a discrete convolution of the load steps
            # with the g-function sampled at whole multiples of the time step, so it can be evaluated with FFTs.
            dt = step_sizes[0]
            kernel = g(np.log((np.arange(1, n + 1) * dt * SEC_IN_HR) / ts))
            # Tb = Tg + (q_dt * g)  (Equation 2.12)
            delta_tb_arr = fftconvolve(scaled_dq, kernel)[:n]
        else:
            delta_tb_arr = np.empty(n, dtype=float)
            for i in range(1, n + 1):
                # Take the last i elements of the reversed time array
                _time = time_values[i] - time_values[0:i]
                g_values = g(np.log((_time * SEC_IN_HR) / ts))
                # Tb = Tg + (q_dt * g)  (Equation 2.12)
                delta_tb_arr[i - 1] = scaled_dq[0:i].dot(g_values)

        q_b = q_dot_b[1:]
        # Borehole wall temperature; superposition onto the (possibly time-varying) undisturbed temperature
        tb = tg + delta_tb_arr
        # Bulk (mean) fluid temperature, Tf = Tb + q_i * R_b^* (Equation 2.13)
        tf_bulk = tb + q_b / h * rb
        # T_out = T_f - Q / (2 * m_dot cp)  (Equation 2.14)
        tf_out = tf_bulk - q_b / (2 * m_dot * cp)

        self.tg_series = tg
        self.tb_series = tb
        self.tf_mean_series = tf_bulk

        return tf_out.tolist(), delta_tb_arr.tolist()

    def compute_g_functions(self, h_min: float, h_max: float):
        if self.is_helical:
            # Helical coil lengths are fixed; the g-function for that length is already set
            return
        # Compute g-functions for a bracketed solution, based on min and max height
        self.gFunction = calc_g_func_for_multiple_lengths(
            self.b_spacing,
            [h_min] if h_min == h_max else [h_min, (h_min + h_max) / 2.0, h_max],
            self.bhe.borehole.r_b,
            self.bhe.borehole.D,
            self.bhe.m_flow_borehole,
            self.bhe_type,
            self.gFunction.log_time,
            self.gFunction.bore_locations,
            self.bhe.fluid,
            self.bhe.pipe,
            self.bhe.grout,
            self.bhe.soil,
        )

    def simulate(self, method: TimestepType) -> tuple[float, float]:
        b = self.b_spacing
        b_over_h = b / self.bhe.borehole.H

        if method == TimestepType.HYBRID and self.bhe.soil.has_hourly_ugt:
            raise ValueError(
                "An hourly undisturbed ground temperature requires the hourly simulation method; "
                "the hybrid time step method assumes a constant undisturbed ground temperature."
            )
        if method == TimestepType.HYBRID and self.is_helical:
            raise ValueError("Helical coils require the hourly simulation method.")

        # Solve for equivalent single U-tube
        self.bhe_eq = self.bhe.to_single()
        # Update short time step object with equivalent single u-tube
        if not self.is_helical:
            self.bhe_eq.calc_sts_g_functions()
        # Combine the short and long-term g-functions. The long term g-function
        # is interpolated for specific B/H and rb/H values.
        g, _ = self.grab_g_function(b_over_h)

        if method == TimestepType.HYBRID:
            if self.hybrid_load is None:
                raise ValueError("Hybrid time step loads are not available for this ground heat exchanger.")
            q_dot = self.hybrid_load.load[2:] * 1000.0  # convert to Watts
            time_values = self.hybrid_load.hour[2:]  # convert to seconds
            self.times = time_values
            self.loading = q_dot

            hp_eft, d_tb = self._simulate_detailed(q_dot, time_values, g)
        elif method == TimestepType.HOURLY:
            n_months = self.end_month - self.start_month + 1
            n_hours = int(n_months / 12.0 * 8760.0)
            q_dot_list = self.hourly_extraction_ground_loads
            if (self.is_helical or self.bhe.soil.has_hourly_ugt) and len(q_dot_list) % 8760 != 0:
                raise ValueError(
                    f"Hourly loads have {len(q_dot_list)} values; with an hourly undisturbed ground temperature or a "
                    "helical coil they must cover whole years (a multiple of 8760, starting January 1 at 00:00). "
                    "A file with both t = 0 and t = 8760 rows has one value too many."
                )
            # How many times does q need to be repeated?
            n_years = ceil(n_hours / 8760)
            if len(q_dot_list) // 8760 < n_years:
                q_dot_list = q_dot_list * n_years
            else:
                n_hours = len(q_dot_list)
            q_dot = -1.0 * np.array(q_dot_list)  # Convert loads to rejection
            # print("Times:",self.times)
            if len(self.times) == 0:
                self.times = np.arange(1, n_hours + 1, 1, dtype=np.float64)
            t = self.times
            self.loading = q_dot

            if self.is_helical:
                self._check_helical_g_range(t)
            hp_eft, d_tb = self._simulate_detailed(q_dot, t, g)
        else:
            raise ValueError("Only hybrid or hourly methods available.")

        self.hp_eft = hp_eft
        self.dTb = d_tb

        return max(hp_eft), min(hp_eft)

    def size(
        self, method: TimestepType, max_height: float, min_height: float, design_max_eft: float, design_min_eft: float
    ) -> None:
        # Size the ground heat exchanger
        def local_objective(h: float):
            self.bhe.borehole.H = h
            this_max_hp_eft, this_min_hp_eft = self.simulate(method=method)
            t_excess = self.cost(this_max_hp_eft, this_min_hp_eft, design_max_eft, design_min_eft)
            return t_excess

        # Make the initial guess variable the average of the heights given
        self.bhe.borehole.H = (max_height + min_height) / 2.0
        # bhe.b.H is updated during sizing
        returned_height = solve_root(
            self.bhe.borehole.H,
            local_objective,
            lower=min_height,
            upper=max_height,
            abs_tol=1.0e-6,
            rel_tol=1.0e-6,
            max_iter=50,
        )

        self.bhe.borehole.H = returned_height

    @staticmethod
    def calculate(_hour_index: int, inlet_temp: float, _flow_rate: float) -> float:
        effectiveness = 0.5
        soil_temp = 20

        return effectiveness * (soil_temp - inlet_temp) + inlet_temp
