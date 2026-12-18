from __future__ import annotations

import json
import math
import time
import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from importlib import resources
from itertools import product
from math import cos, isclose, sin
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.optimize import minimize

from ghedesigner.constants import (
    BOREHOLES_PER_SQUARE_METER,
    DAYS_IN_YEAR,
    DLA_BINS_PER_LEVEL,
    DLA_EXPANSION_RATE,
    HORZ_LIBRARY_FILENAME,
    HOURS_IN_YEAR,
    IDX_COMPARISON_OFFSET_1,
    IDX_COMPARISON_OFFSET_2,
    PI_OVER_2,
    SEC_IN_DAY,
    SEC_IN_HR,
    SEC_IN_YEAR,
    SIMULATION_CONSTANT_COP_COOLING_OFFSET,
    SIMULATION_CONSTANT_COP_HEATING_OFFSET,
    SIMULATION_OPERATING_TEMPERATURE_DIFFERENCE,
    TWO_PI,
)
from ghedesigner.enums import CentralLoopType, DesignGeomType, SimCompType, SourceSinkOpMode
from ghedesigner.ghe.domains import polygonal_land_constraint_multi_field
from ghedesigner.ghe.horizontal_pipe_heat_exchange import calc_pipe_wall_resistance
from ghedesigner.ghe.hp_hybrid_loads_processor import ProcessLoads
from ghedesigner.ghe.manager import GroundHeatExchanger
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.media import Fluid, Soil
from ghedesigner.network import (
    FLOW_TOLERANCE,
    MASS_BALANCE_TOLERANCE,
    BranchType,
    HydraulicType,
    NetworkBranch,
    NetworkGraph,
    NetworkType,
    compile_network,
    component_type_map,
    horizontal_thermal_connections,
)
from ghedesigner.output import columns as csv_columns
from ghedesigner.utilities import (
    HPmodel,
    constant_cop_temperature,
    get_building_loads,
    get_combined_load_source,
    load_input_file,
)
from ghedesigner.validate import validate_sizing_load_sources


class DynamicAggregator:
    """
    Implements dynamic load aggregation to reduce temporal superposition
    complexity using expanding time bins.
    """

    def __init__(
        self,
        total_sim_time_sec: float,
        exp_rate: float = 1.62,
        bins_per_level: int = 9,
        base_dt_sec: float = 3600.0,
        constant_time_step=True,
    ):
        self.exp_rate = exp_rate
        self.bins_per_level = bins_per_level
        self.constant_time_step = constant_time_step
        self.base_dt_sec = base_dt_sec

        dt = base_dt_sec
        t = 0.0
        dts_list = []

        # Initialize expanding bins covering the full simulation runtime
        while t < total_sim_time_sec + base_dt_sec:
            for _ in range(bins_per_level):
                t += dt
                dts_list.append(dt)
                if t >= total_sim_time_sec + base_dt_sec:
                    break
            dt *= exp_rate

        self.dts = np.array(dts_list, dtype=float)
        self.num_bins = len(self.dts)
        self.energy_bins = np.zeros(self.num_bins, dtype=float)

        # Pre-compute bin ages for evaluating response functions
        self.bin_ages = np.cumsum(self.dts)
        # Loads are shifted into the aggregator after their timestep has elapsed,
        # so each bin is one base interval older at the evaluation timestep.
        self.response_ages = self.bin_ages + self.base_dt_sec
        self.last_idx = 0
        self.dts_reciprocal = 1.0 / self.dts
        if constant_time_step:
            self.constant_frac_shift = np.zeros(self.num_bins, dtype=float)
            self.constant_frac_shift[:-1] = base_dt_sec * self.dts_reciprocal[:-1]
        self.deltas = np.zeros(self.num_bins, dtype=float)
        self.average_vals = np.zeros(self.num_bins, dtype=float)

    def shift_and_add(self, new_value: float, current_dt_sec: float, idx_timestep: int):
        """
        Shifts historical values further into the load history and adds the new timestep value.
        Tracking last_idx ensures idempotent shifts if called multiple times by coupled components.
        """
        if idx_timestep > self.last_idx:
            constant_time_step = self.constant_time_step
            if constant_time_step:
                frac_shift = self.constant_frac_shift
            else:
                frac_shift = current_dt_sec * self.dts_reciprocal
                frac_shift[-1] = 0.0
            energy_bins = self.energy_bins
            deltas = self.deltas
            np.multiply(energy_bins, frac_shift, out=deltas)
            energy_bins -= deltas
            energy_bins[1:] += deltas[:-1]
            if constant_time_step:
                energy_bins[0] += new_value * self.base_dt_sec
            else:
                energy_bins[0] += new_value * current_dt_sec
            self.last_idx = idx_timestep

    def get_step_changes(self) -> np.ndarray:
        """Returns the discrete step changes between consecutive averaged bins."""
        average_vals = self.average_vals
        np.multiply(self.energy_bins, self.dts_reciprocal, out=average_vals)
        average_vals[:-1] = average_vals[:-1] - average_vals[1:]
        return average_vals

    def clear_history(self):
        self.energy_bins = np.zeros(self.num_bins, dtype=float)
        self.last_idx = 0


def timestep_params_generator(time_array: np.ndarray) -> tuple[float, bool]:
    time_differences_sec = np.diff(time_array) * SEC_IN_HR
    if time_differences_sec.size == 0:
        return SEC_IN_HR, True

    base_dt_sec = float(time_differences_sec[0])
    constant_time_step = bool(np.allclose(time_differences_sec, base_dt_sec))
    return base_dt_sec, constant_time_step


class BaseSimComp(ABC):
    def __init__(self) -> None:
        self.name: str | None = None
        self.comp_type: SimCompType | None = None
        self.matrix_size: int | None = None
        self.row_index: int | None = None
        self.downstream_index: int | None = None
        self.inlet_index: int | None = None
        self.downstream_device = None

    @abstractmethod
    def generate_matrix(
        self,
        mass_bldg,
        mass_loop,
        mass_loop_bldg,
        mass_flow_ghe,
        mass_loop_ghe,
        idx_timestep: int,
        configuration,
        method,
    ):
        pass

    @abstractmethod
    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        pass

    def calc_energy(self) -> None:
        pass


class IsolatedHorizontalPipe(BaseSimComp):
    def __init__(
        self,
        name: str,
        length: float,
        num_segments: int,
        pipe: Pipe,
        soil: Soil,
        fluid: Fluid,
        num_timesteps: int,
        time_array: np.ndarray,
        q_prime_interp,
        beta: float,
        ugt_avg: float,
        ugt_amp1: float,
        ugt_phase1: float,
        ugt_amp2: float,
        ugt_phase2: float,
        depth: float,
        time_step_params: tuple[float, bool],
        load_method: str = "hourly",
    ):
        super().__init__()
        self.name = name
        self.comp_type = SimCompType.ISOLATED_HORIZONTAL_PIPE
        self.num_timesteps = num_timesteps
        self.time_array = time_array
        self.base_dt_sec, self.constant_time_step = time_step_params

        self.num_segments = num_segments
        self.matrix_rows = 3 * num_segments + 1

        self.q_prime_interp = q_prime_interp
        self.beta = beta
        self.soil = soil
        self.fluid = fluid
        self.cp = fluid.cp

        # UGT Model Parameters (Two-Harmonic)
        self.ugt_avg = ugt_avg
        self.ugt_amp1 = ugt_amp1
        self.ugt_phase1 = ugt_phase1
        self.ugt_amp2 = ugt_amp2
        self.ugt_phase2 = ugt_phase2
        self.depth = depth
        self.alpha_s = self.soil.k / self.soil.rho_cp
        if isinstance(pipe.r_out, list):
            raise TypeError("Expected pipe.r_out to be a float, but got a list.")

        self.t_p = (pipe.r_out**2) / self.alpha_s

        # Geometry & Discretization
        self.length = length
        self.L_seg = length / float(self.num_segments)
        self.V_seg = np.pi * cast(float, pipe.r_in) ** 2 * self.L_seg
        self.C_f_seg = self.V_seg * fluid.rho * self.cp  # * 2.2 #testing value
        self.two_pi_k = TWO_PI * self.soil.k

        initial_ugt = self.calculate_current_ugt(self.time_array[0] * SEC_IN_HR)

        # --- DYNAMIC STATE ARRAYS ---
        self.t_mean_seg = np.full((self.num_segments, num_timesteps), initial_ugt, dtype=float)
        self.q_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)
        self.dtheta_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)  # Tracking temp steps
        self.t_out_seg = np.full((self.num_segments, num_timesteps), initial_ugt, dtype=float)
        self.history_term_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)

        self.t_in = np.full(num_timesteps, initial_ugt, dtype=float)
        self.t_out = np.full(num_timesteps, initial_ugt, dtype=float)
        self.y_n = np.zeros(num_timesteps, dtype=float)

        # Initialize load aggregation if specified
        self.load_method = load_method
        if self.load_method == "load_aggregation_hourly":
            total_sim_time_sec = (self.time_array[-1] - self.time_array[0]) * SEC_IN_HR
            self.aggregators = [
                DynamicAggregator(
                    total_sim_time_sec,
                    exp_rate=DLA_EXPANSION_RATE,
                    bins_per_level=DLA_BINS_PER_LEVEL,
                    base_dt_sec=self.base_dt_sec,
                    constant_time_step=self.constant_time_step,
                )
                for _ in range(self.num_segments)
            ]
            tau_agg = self.aggregators[0].response_ages / self.t_p
            self.y_agg_evals = self.two_pi_k * self.q_prime_interp(tau_agg)
        elif self.constant_time_step:
            tau_vals = (self.time_array[-1] - self.time_array[0:-1]) * SEC_IN_HR / self.t_p
            self.y_evals = self.two_pi_k * self.q_prime_interp(tau_vals)

    def calculate_current_ugt(self, current_time_sec: float) -> float:
        t_days = current_time_sec / (24.0 * 3600.0)
        t_p = 365.0

        t_p_sec = 365.0 * 24.0 * 3600.0
        attenuation1 = self.depth * math.sqrt((1.0 * math.pi) / (self.alpha_s * t_p_sec))
        attenuation2 = self.depth * math.sqrt((2.0 * math.pi) / (self.alpha_s * t_p_sec))

        term1 = (
            math.exp(-attenuation1)
            * self.ugt_amp1
            * math.cos(((2.0 * math.pi * 1.0) / t_p) * (t_days - self.ugt_phase1) - attenuation1)
        )
        term2 = (
            math.exp(-attenuation2)
            * self.ugt_amp2
            * math.cos(((2.0 * math.pi * 2.0) / t_p) * (t_days - self.ugt_phase2) - attenuation2)
        )

        return self.ugt_avg - term1 - term2

    def compute_history_terms(self, idx_timestep: int):
        if getattr(self, "load_method", "hourly") == "load_aggregation_hourly":
            if idx_timestep > IDX_COMPARISON_OFFSET_1:
                dt_sec = (self.time_array[idx_timestep - 1] - self.time_array[idx_timestep - 2]) * SEC_IN_HR
                prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
                prev_ugt = self.calculate_current_ugt(prev_time_sec)

                for k in range(self.num_segments):
                    theta_prev = self.t_mean_seg[k, idx_timestep - 1] - prev_ugt
                    self.aggregators[k].shift_and_add(theta_prev, dt_sec, idx_timestep)
                    dtheta_b = self.aggregators[k].get_step_changes()
                    self.history_term_seg[k, idx_timestep] = np.dot(dtheta_b, self.y_agg_evals)

            else:
                for k in range(self.num_segments):
                    self.aggregators[k].clear_history()

            current_dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
            current_tau = current_dt_sec / self.t_p
            self.y_n[idx_timestep] = self.two_pi_k * self.q_prime_interp(current_tau)
            return

        y_transient_array = np.zeros(idx_timestep, dtype=float)

        if idx_timestep > IDX_COMPARISON_OFFSET_1:
            if self.constant_time_step:
                y_transient_array[0 : idx_timestep - 1] = self.y_evals[-idx_timestep:-1]
            else:
                dt_sec_array = (self.time_array[idx_timestep] - self.time_array[0:idx_timestep]) * SEC_IN_HR
                tau_array = dt_sec_array / self.t_p  # Convert to dimensionless time

                # Ask for q' using tau
                q_prime_array = self.q_prime_interp(tau_array)
                y_transient_array[0:idx_timestep] = self.two_pi_k * q_prime_array

        if self.constant_time_step:
            self.y_n[idx_timestep] = self.y_evals[-1]
        else:
            current_dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
            current_tau = current_dt_sec / self.t_p  # Convert to dimensionless time

            # Ask for q' using tau
            q_prime_current = self.q_prime_interp(current_tau)
            self.y_n[idx_timestep] = self.two_pi_k * q_prime_current

        for k in range(self.num_segments):
            sum_k = np.dot(self.dtheta_seg[k, 1:idx_timestep], y_transient_array[0 : idx_timestep - 1])

            self.history_term_seg[k, idx_timestep] = sum_k

    def generate_matrix(
        self,
        _mass_bldg,
        mass_loop,
        _mass_loop_bldg,
        mass_flow_pipe,
        _mass_loop_ghe,
        idx_timestep,
        configuration,
        _method,
    ):
        self.compute_history_terms(idx_timestep)

        rows = [np.zeros(self.matrix_size, dtype=np.float64) for _ in range(self.matrix_rows)]
        rhs = [0.0 for _ in range(self.matrix_rows)]

        dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
        cap_coeff = self.C_f_seg / dt_sec

        m_cp = mass_flow_pipe * self.cp
        yn = self.y_n[idx_timestep]

        idx_t_in = self.row_index
        idx_t_out_final = self.row_index + 3 * self.num_segments

        if configuration == CentralLoopType.ONEPIPE:
            rows[0][idx_t_in] = (mass_loop - mass_flow_pipe) * self.cp
            rows[0][idx_t_out_final] = m_cp
            rows[0][self.downstream_index] = -mass_loop * self.cp

        elif configuration == CentralLoopType.TWOPIPE:
            rows[0][idx_t_out_final] = 1.0
            rows[0][self.downstream_index] = -1.0

        current_time_sec = self.time_array[idx_timestep] * SEC_IN_HR
        prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
        current_ugt = self.calculate_current_ugt(current_time_sec)
        prev_ugt = self.calculate_current_ugt(prev_time_sec)

        for k in range(self.num_segments):
            idx_t_m = self.row_index + 3 * k + 1
            idx_q = self.row_index + 3 * k + 2
            idx_t_out = self.row_index + 3 * k + 3
            idx_t_in_seg = self.row_index if k == 0 else self.row_index + 3 * (k - 1) + 3

            t_m_prev = self.t_mean_seg[k, idx_timestep - 1]

            # Eq 1: Ground Admittance formulation
            rows[3 * k + 1][idx_q] = 1.0
            rows[3 * k + 1][idx_t_m] = -yn
            rhs[3 * k + 1] = self.history_term_seg[k, idx_timestep] + yn * (-current_ugt - t_m_prev + prev_ugt)

            # Eq 2: Mean Temp
            rows[3 * k + 2][idx_t_in_seg] = -1.0
            rows[3 * k + 2][idx_t_m] = 2.0
            rows[3 * k + 2][idx_t_out] = -1.0

            # Eq 3: Energy Bal w/ Capacitance
            rows[3 * k + 3][idx_t_in_seg] = abs(m_cp)
            rows[3 * k + 3][idx_t_out] = -abs(m_cp)
            rows[3 * k + 3][idx_q] = -self.L_seg
            rows[3 * k + 3][idx_t_m] = -cap_coeff
            rhs[3 * k + 3] = -cap_coeff * t_m_prev

        return rows, rhs

    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        # if detailed:
        #     self.t_in[idx_timestep] = x_vector[self.row_index]

        current_time_sec = self.time_array[idx_timestep] * SEC_IN_HR
        prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
        current_ugt = self.calculate_current_ugt(current_time_sec)
        prev_ugt = self.calculate_current_ugt(prev_time_sec)

        self.t_in[idx_timestep] = x_vector[self.row_index]

        for k in range(self.num_segments):
            self.t_mean_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 1]

            if detailed:
                self.q_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 2]
                self.t_out_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 3]

        for k in range(self.num_segments):
            # Calculate and store the discrete driving potential step (dtheta) that just occurred
            theta_n = self.t_mean_seg[k, idx_timestep] - current_ugt
            theta_n_minus_1 = self.t_mean_seg[k, idx_timestep - 1] - prev_ugt
            self.dtheta_seg[k, idx_timestep] = theta_n - theta_n_minus_1

        if detailed:
            self.t_out[idx_timestep] = self.t_out_seg[-1, idx_timestep]


class CoupledHorizontalPipe(BaseSimComp):
    def __init__(
        self,
        name: str,
        length: float,
        num_segments: int,
        pipe: Pipe,
        soil: Soil,
        fluid: Fluid,
        num_timesteps: int,
        time_array: np.ndarray,
        q_prime_even_interp,
        q_prime_odd_interp,
        beta: float,
        ugt_avg: float,
        ugt_amp1: float,
        ugt_phase1: float,
        ugt_amp2: float,
        ugt_phase2: float,
        depth: float,
        time_step_params: tuple[float, bool],
        counter_flow: bool = False,
        load_method: str = "hourly",
    ):
        super().__init__()
        self.name = name
        self.comp_type = SimCompType.COUPLED_HORIZONTAL_PIPE
        self.counter_flow = counter_flow
        self.num_timesteps = num_timesteps
        self.time_array = time_array
        self.num_segments = num_segments
        self.base_dt_sec, self.constant_time_step = time_step_params
        self.matrix_rows = 3 * num_segments + 1

        self.q_prime_even_interp = q_prime_even_interp
        self.q_prime_odd_interp = q_prime_odd_interp

        self.coupled_pipe: CoupledHorizontalPipe | None = None

        self.beta = beta
        self.soil = soil
        self.fluid = fluid
        self.cp = fluid.cp

        self.ugt_avg = ugt_avg
        self.ugt_amp1 = ugt_amp1
        self.ugt_phase1 = ugt_phase1
        self.ugt_amp2 = ugt_amp2
        self.ugt_phase2 = ugt_phase2
        self.depth = depth
        self.alpha_s = self.soil.k / self.soil.rho_cp
        if isinstance(pipe.r_out, list):
            raise TypeError("Expected pipe.r_out to be a float, but got a list.")

        self.t_p = (pipe.r_out**2) / self.alpha_s

        self.length = length
        self.L_seg = length / float(self.num_segments)
        self.V_seg = np.pi * cast(float, pipe.r_in) ** 2 * self.L_seg
        self.C_f_seg = self.V_seg * fluid.rho * self.cp  # * 2.2 #testing value
        self.two_pi_k = TWO_PI * self.soil.k

        initial_ugt = self.calculate_current_ugt(self.time_array[0] * SEC_IN_HR)

        self.t_mean_seg = np.full((self.num_segments, num_timesteps), initial_ugt, dtype=float)
        self.q_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)
        self.dtheta_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)
        self.t_out_seg = np.full((self.num_segments, num_timesteps), initial_ugt, dtype=float)
        self.history_term_seg = np.zeros((self.num_segments, num_timesteps), dtype=float)

        self.t_in = np.full(num_timesteps, initial_ugt, dtype=float)
        self.t_out = np.full(num_timesteps, initial_ugt, dtype=float)

        self.y_n = np.zeros(num_timesteps, dtype=float)
        self.y_cross = np.zeros(num_timesteps, dtype=float)

        self.load_method = load_method
        if self.load_method == "load_aggregation_hourly":
            total_sim_time_sec = (self.time_array[-1] - self.time_array[0]) * SEC_IN_HR
            self.aggregators = [
                DynamicAggregator(
                    total_sim_time_sec,
                    exp_rate=DLA_EXPANSION_RATE,
                    bins_per_level=DLA_BINS_PER_LEVEL,
                    base_dt_sec=self.base_dt_sec,
                    constant_time_step=self.constant_time_step,
                )
                for _ in range(self.num_segments)
            ]
            tau_agg = self.aggregators[0].response_ages / self.t_p
            y_even_agg = self.two_pi_k * self.q_prime_even_interp(tau_agg)
            y_odd_agg = self.two_pi_k * self.q_prime_odd_interp(tau_agg)
            self.y_self_agg_evals = (y_even_agg + y_odd_agg) / 2.0
            self.y_cross_agg_evals = (y_even_agg - y_odd_agg) / 2.0
        elif self.constant_time_step:
            tau_vals = (self.time_array[-1] - self.time_array[:-1]) * SEC_IN_HR / self.t_p
            y_even_evals = self.two_pi_k * self.q_prime_even_interp(tau_vals)
            y_odd_evals = self.two_pi_k * self.q_prime_odd_interp(tau_vals)
            self.y_self_evals = (y_even_evals + y_odd_evals) * 0.5
            self.y_cross_evals = (y_even_evals - y_odd_evals) * 0.5

    def calculate_current_ugt(self, current_time_sec: float) -> float:
        t_days = current_time_sec / SEC_IN_DAY
        t_p = DAYS_IN_YEAR
        t_p_sec = SEC_IN_YEAR
        attenuation1 = self.depth * math.sqrt((1.0 * math.pi) / (self.alpha_s * t_p_sec))
        attenuation2 = self.depth * math.sqrt((2.0 * math.pi) / (self.alpha_s * t_p_sec))
        term1 = (
            math.exp(-attenuation1)
            * self.ugt_amp1
            * math.cos(((2.0 * math.pi * 1.0) / t_p) * (t_days - self.ugt_phase1) - attenuation1)
        )
        term2 = (
            math.exp(-attenuation2)
            * self.ugt_amp2
            * math.cos(((2.0 * math.pi * 2.0) / t_p) * (t_days - self.ugt_phase2) - attenuation2)
        )
        return self.ugt_avg - term1 - term2

    def compute_history_terms(self, idx_timestep: int):
        if self.coupled_pipe is None:
            raise ValueError("History terms cannot be computed without a defined coupled pipe.")

        if getattr(self, "load_method", "hourly") == "load_aggregation_hourly":
            if idx_timestep > IDX_COMPARISON_OFFSET_1:
                dt_sec = (self.time_array[idx_timestep - 1] - self.time_array[idx_timestep - 2]) * SEC_IN_HR
                prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
                prev_ugt = self.calculate_current_ugt(prev_time_sec)
                prev_ugt_neighbor = self.coupled_pipe.calculate_current_ugt(prev_time_sec)

                for k in range(self.num_segments):
                    # Safely shift self
                    theta_prev = self.t_mean_seg[k, idx_timestep - 1] - prev_ugt
                    self.aggregators[k].shift_and_add(theta_prev, dt_sec, idx_timestep)

                    # Safely shift neighbor ensuring asynchronous state consistency
                    neighbor_k = self.num_segments - 1 - k if self.counter_flow else k
                    theta_prev_neighbor = self.coupled_pipe.t_mean_seg[neighbor_k, idx_timestep - 1] - prev_ugt_neighbor
                    self.coupled_pipe.aggregators[neighbor_k].shift_and_add(theta_prev_neighbor, dt_sec, idx_timestep)

                    dtheta_b_self = self.aggregators[k].get_step_changes()
                    sum_self = np.dot(dtheta_b_self, self.y_self_agg_evals)

                    dtheta_b_cross = self.coupled_pipe.aggregators[neighbor_k].get_step_changes()
                    sum_cross = np.dot(dtheta_b_cross, self.y_cross_agg_evals)

                    self.history_term_seg[k, idx_timestep] = sum_self + sum_cross
            else:
                for k in range(self.num_segments):
                    self.aggregators[k].clear_history()

            current_dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
            current_tau = current_dt_sec / self.t_p
            y_even_cur = self.two_pi_k * self.q_prime_even_interp(current_tau)
            y_odd_cur = self.two_pi_k * self.q_prime_odd_interp(current_tau)
            self.y_n[idx_timestep] = (y_even_cur + y_odd_cur) / 2.0
            self.y_cross[idx_timestep] = (y_even_cur - y_odd_cur) / 2.0
            return

        y_self_array = np.zeros(idx_timestep, dtype=float)
        y_cross_array = np.zeros(idx_timestep, dtype=float)

        if idx_timestep > IDX_COMPARISON_OFFSET_1:
            if self.constant_time_step:
                y_self_array[0 : idx_timestep - 1] = self.y_self_evals[-idx_timestep:-1]
                y_cross_array[0 : idx_timestep - 1] = self.y_cross_evals[-idx_timestep:-1]
            else:
                dt_sec_array = (self.time_array[idx_timestep] - self.time_array[0:idx_timestep]) * SEC_IN_HR
                tau_array = dt_sec_array / self.t_p  # Convert to dimensionless time

                # Ask for q' using tau
                y_even_array = self.two_pi_k * self.q_prime_even_interp(tau_array)
                y_odd_array = self.two_pi_k * self.q_prime_odd_interp(tau_array)

                y_self_array[0:idx_timestep] = (y_even_array + y_odd_array) / 2.0
                y_cross_array[0:idx_timestep] = (y_even_array - y_odd_array) / 2.0

        if self.constant_time_step:
            self.y_n[idx_timestep] = self.y_self_evals[-1]
            self.y_cross[idx_timestep] = self.y_cross_evals[-1]
        else:
            current_dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
            current_tau = current_dt_sec / self.t_p  # Convert to dimensionless time

            # Ask for q' using tau
            y_even_cur = self.two_pi_k * self.q_prime_even_interp(current_tau)
            y_odd_cur = self.two_pi_k * self.q_prime_odd_interp(current_tau)

            self.y_n[idx_timestep] = (y_even_cur + y_odd_cur) / 2.0
            self.y_cross[idx_timestep] = (y_even_cur - y_odd_cur) / 2.0

        for k in range(self.num_segments):
            sum_self = np.dot(self.dtheta_seg[k, 1:idx_timestep], y_self_array[0 : idx_timestep - 1])

            neighbor_k = self.num_segments - 1 - k if self.counter_flow else k
            sum_cross = np.dot(
                self.coupled_pipe.dtheta_seg[neighbor_k, 1:idx_timestep], y_cross_array[0 : idx_timestep - 1]
            )

            self.history_term_seg[k, idx_timestep] = sum_self + sum_cross

    def generate_matrix(
        self,
        _mass_bldg,
        mass_loop,
        _mass_loop_bldg,
        mass_flow_pipe,
        _mass_loop_ghe,
        idx_timestep,
        configuration,
        _method,
    ):
        if self.coupled_pipe is None:
            raise ValueError("Simulation matrix cannot be computed without a defined coupled pipe.")
        self.compute_history_terms(idx_timestep)

        rows = [np.zeros(self.matrix_size, dtype=np.float64) for _ in range(self.matrix_rows)]
        rhs = [0.0 for _ in range(self.matrix_rows)]

        dt_sec = (self.time_array[idx_timestep] - self.time_array[idx_timestep - 1]) * SEC_IN_HR
        cap_coeff = self.C_f_seg / dt_sec
        m_cp = mass_flow_pipe * self.cp

        idx_t_in = self.row_index
        idx_t_out_final = self.row_index + 3 * self.num_segments

        if configuration == CentralLoopType.ONEPIPE:
            rows[0][idx_t_in] = (mass_loop - mass_flow_pipe) * self.cp
            rows[0][idx_t_out_final] = m_cp
            rows[0][self.downstream_index] = -mass_loop * self.cp
        elif configuration == CentralLoopType.TWOPIPE:
            rows[0][idx_t_out_final] = 1.0
            rows[0][self.downstream_index] = -1.0

        current_time_sec = self.time_array[idx_timestep] * SEC_IN_HR
        prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
        current_ugt = self.calculate_current_ugt(current_time_sec)
        prev_ugt = self.calculate_current_ugt(prev_time_sec)

        for k in range(self.num_segments):
            idx_t_m = self.row_index + 3 * k + 1
            idx_q_self = self.row_index + 3 * k + 2
            idx_t_out = self.row_index + 3 * k + 3

            idx_t_in_seg = self.row_index if k == 0 else self.row_index + 3 * (k - 1) + 3

            # Eq 1: Ground Admittance formulation
            rows[3 * k + 1][idx_q_self] = 1.0
            rows[3 * k + 1][idx_t_m] = -self.y_n[idx_timestep]

            # THE THERMAL BRIDGE: Linking to the neighbor's temperature state
            neighbor_k = self.num_segments - 1 - k if self.counter_flow else k
            idx_t_m_neighbor = self.coupled_pipe.row_index + 3 * neighbor_k + 1
            rows[3 * k + 1][idx_t_m_neighbor] = -self.y_cross[idx_timestep]

            t_m_prev = self.t_mean_seg[k, idx_timestep - 1]
            t_m_neighbor_prev = self.coupled_pipe.t_mean_seg[neighbor_k, idx_timestep - 1]

            rhs_self = self.y_n[idx_timestep] * (-current_ugt - t_m_prev + prev_ugt)
            rhs_cross = self.y_cross[idx_timestep] * (-current_ugt - t_m_neighbor_prev + prev_ugt)

            rhs[3 * k + 1] = self.history_term_seg[k, idx_timestep] + rhs_self + rhs_cross

            # Eq 2: Mean Temp
            rows[3 * k + 2][idx_t_in_seg] = -1.0
            rows[3 * k + 2][idx_t_m] = 2.0
            rows[3 * k + 2][idx_t_out] = -1.0

            # Eq 3: Energy Bal w/ Capacitance
            rows[3 * k + 3][idx_t_in_seg] = m_cp
            rows[3 * k + 3][idx_t_out] = -m_cp
            rows[3 * k + 3][idx_q_self] = -self.L_seg
            rows[3 * k + 3][idx_t_m] = -cap_coeff
            rhs[3 * k + 3] = -cap_coeff * t_m_prev

        return rows, rhs

    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        if detailed:
            self.t_in[idx_timestep] = x_vector[self.row_index]

        current_time_sec = self.time_array[idx_timestep] * SEC_IN_HR
        prev_time_sec = self.time_array[idx_timestep - 1] * SEC_IN_HR
        current_ugt = self.calculate_current_ugt(current_time_sec)
        prev_ugt = self.calculate_current_ugt(prev_time_sec)

        for k in range(self.num_segments):
            self.t_mean_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 1]

            if detailed:
                self.q_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 2]
                self.t_out_seg[k, idx_timestep] = x_vector[self.row_index + 3 * k + 3]

            # Calculate and store the discrete driving potential step (dtheta) that just occurred
            theta_n = self.t_mean_seg[k, idx_timestep] - current_ugt
            theta_n_minus_1 = self.t_mean_seg[k, idx_timestep - 1] - prev_ugt
            self.dtheta_seg[k, idx_timestep] = theta_n - theta_n_minus_1

        if detailed:
            self.t_out[idx_timestep] = self.t_out_seg[-1, idx_timestep]


class SourceSinkHeatExchanger(BaseSimComp):
    MATRIX_ROWS = 1

    def __init__(self, hx_id: str, hx_data: dict, tg: float, num_timesteps: int) -> None:
        super().__init__()
        self.name = hx_id
        self.comp_type = SimCompType.SOURCE_SINK_HEAT_EXCHANGER
        self.cp: float | None = None
        self.num_timesteps = num_timesteps

        self.effectiveness = hx_data["effectiveness_fraction"]
        self.source_temp = hx_data["source_temperature_c"]
        self.source_flow_rate = hx_data["source_mass_flow_rate_kg_per_s"]
        self.cut_in_temp = hx_data["cut_in_temperature_c"]
        self.cut_out_temp = hx_data["cut_out_temperature_c"]
        self.t_in = np.full(self.num_timesteps, tg, dtype=float)
        self.t_out = np.full(self.num_timesteps, tg, dtype=float)
        self.control_t_in = np.full(self.num_timesteps, tg, dtype=float)
        self.op_mode = SourceSinkOpMode.SOURCE if self.cut_out_temp > self.cut_in_temp else SourceSinkOpMode.SINK
        self.was_running_last_time = False
        self.operating = np.full(self.num_timesteps, False, dtype=bool)

        # Validate hysteresis definition
        if self.op_mode == SourceSinkOpMode.SOURCE and self.cut_in_temp >= self.cut_out_temp:
            raise ValueError("SOURCE mode requires cut_in_temp < cut_out_temp")

        if self.op_mode == SourceSinkOpMode.SINK and self.cut_in_temp <= self.cut_out_temp:
            raise ValueError("SINK mode requires cut_in_temp > cut_out_temp")

    def is_running(self, t_in: float) -> bool:
        # Hysteresis assumes a proper band:
        #  - SOURCE (heating): cut_in_temp < cut_out_temp
        #  - SINK (cooling): cut_out_temp < cut_in_temp (on at higher temp, off at lower)
        if self.op_mode == SourceSinkOpMode.SOURCE:
            # Turn ON when cold
            if t_in < self.cut_in_temp:
                self.was_running_last_time = True
                return True

            # Stay ON until it rises above cut_out
            if self.was_running_last_time and t_in <= self.cut_out_temp:
                return True

            self.was_running_last_time = False
            return False

        elif self.op_mode == SourceSinkOpMode.SINK:
            # Turn ON when hot
            if t_in > self.cut_in_temp:
                self.was_running_last_time = True
                return True

            # Stay ON until it drops below cut_out
            if self.was_running_last_time and t_in >= self.cut_out_temp:
                return True

            self.was_running_last_time = False
            return False

        self.was_running_last_time = False
        return False

    def generate_matrix(
        self,
        _mass_bldg: float,
        mass_loop: float,
        _mass_loop_bldg: float,
        _mass_flow_ghe: float,
        _mass_loop_ghe: float,
        idx_timestep: int,
        _configuration: CentralLoopType,
        _method: str,
    ) -> tuple[list[np.ndarray], list[float]]:
        if self.cp is None:
            raise ValueError("cp is uninitialized")
        if self.matrix_size is None:
            raise ValueError("matrix_size is uninitialized")
        t_in = self.t_in[0] if idx_timestep == 1 else self.t_in[idx_timestep - 2]
        self.control_t_in[idx_timestep - 1] = t_in
        is_running = self.is_running(t_in)
        self.operating[idx_timestep - 1] = is_running
        m_flow_source: float = self.source_flow_rate if is_running else 0.0
        c_source = m_flow_source * self.cp
        c_loop = mass_loop * self.cp
        c_min = min(c_source, c_loop)
        eff_c_min = self.effectiveness * c_min
        row = np.zeros(self.matrix_size, dtype=np.float64)

        # (C_loop - εCmin)*T_d,in - C_loop*T_d,out = -(εCmin)*T_s,in
        row[self.row_index] = c_loop - eff_c_min
        row[self.downstream_index] = -c_loop
        rhs = -eff_c_min * self.source_temp

        rows = [row]
        rhs = [rhs]

        return rows, rhs

    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        self.t_in[idx_timestep - 1] = x_vector[self.row_index]
        if detailed:
            self.t_out[idx_timestep - 1] = x_vector[self.downstream_index]


def _district_ghe_manager(ghe_data: dict, soil_data: dict, fluid: Fluid) -> GroundHeatExchanger:
    manager = GroundHeatExchanger.init_from_dictionary(
        ghe_data,
        {
            "fluid_type": fluid.name,
            "concentration_percent": fluid.concentration_percent,
            "property_evaluation_temperature_c": fluid.temperature,
        },
        soil_inputs=soil_data,
    )
    manager.ghe_setup(ghe_data)
    return manager


class GHX(BaseSimComp):
    MATRIX_ROWS = 4

    def __init__(
        self,
        ghe_id: str,
        ghe_data: dict,
        soil_data: dict,
        fluid: Fluid,
        loop_config: CentralLoopType,
        num_timesteps: int,
        time_array: np.ndarray[tuple[int], np.dtype[np.float64]],
        time_step_params: tuple[float, bool],
        sizing_end_month=240,
        load_method: str = "hourly",
        *,
        prepared_manager: GroundHeatExchanger | None = None,
    ):
        super().__init__()
        self.name: str = ghe_id
        self.ID = ghe_id
        self.comp_type = SimCompType.GROUND_HEAT_EXCHANGER
        self.height = None
        self.m_dot_total = None
        self.loop_config = loop_config
        self.matrix_rows = self.MATRIX_ROWS
        self.sizing_end_month = sizing_end_month
        self.search, self.search_time = None, None
        self.num_timesteps = num_timesteps
        self.is_bypassed = False
        self.time_differences = np.diff(time_array)
        self.base_dt_sec, self.constant_time_step = time_step_params

        self.ghe_manager = prepared_manager or _district_ghe_manager(ghe_data, soil_data, fluid)
        # The system applies the field's flag to the district design; each field search explores sizes freely.
        self.continue_if_design_unmet = self.ghe_manager.continue_if_design_unmet
        self.ghe_manager.continue_if_design_unmet = True

        self.fluid = self.ghe_manager.fluid
        self.bh_type = self.ghe_manager.pipe.type
        self.split_ratio: float = 0.1

        self.time_array = time_array

        self.num_timesteps = num_timesteps
        self.history_terms, self.total_values_ghe, self.q_ghe = (
            np.full(self.num_timesteps + 1, self.ghe_manager.soil.ugt, dtype=float),
            np.zeros(self.num_timesteps, dtype=float),
            np.zeros(self.num_timesteps, dtype=float),
        )

        self.t_in = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_mean = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_mix_out = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_out = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)

        self.cp = self.ghe_manager.fluid.cp
        self.tg = self.ghe_manager.soil.ugt

        self.b = None
        self.g = None
        self.ts = None
        self.nbh: int = 0
        self.bh_effective_resist = None
        self.c_n = None
        self.borefield_coordinates = None
        self.dq = None
        self.dim_less_time = None
        self.gfunction_evals = None
        self.step_gfunction_evals = None

        self.load_method = load_method

        if load_method == "load_aggregation_hourly":
            total_sim_time_sec = (self.time_array[-1] - self.time_array[0]) * SEC_IN_HR
            self.aggregator = DynamicAggregator(
                total_sim_time_sec,
                exp_rate=DLA_EXPANSION_RATE,
                bins_per_level=DLA_BINS_PER_LEVEL,
                base_dt_sec=self.base_dt_sec,
                constant_time_step=self.constant_time_step,
            )
            self.g_agg = None

        if self.ghe_manager.is_sizable:
            self.ghe_designed = False
            self.base_max_eft = self.ghe_manager.max_eft
            self.base_min_eft = self.ghe_manager.min_eft
        else:
            if self.ghe_manager.current_ghe is None:
                self.design_new_ghe()
            else:
                self.ghe_designed = True
                self.borefield_coordinates = self.ghe_manager.pre_designed_locations
            self.update_ghe_parameters()

        self.mass_flow_ghe = 0.0
        self.m_ghe_array = np.zeros(num_timesteps, dtype=float)
        self.pump_mass_flow = np.zeros(num_timesteps, dtype=float)
        self.local_recirculation_flow = np.zeros(num_timesteps, dtype=float)
        self.P_ghe_cp = np.zeros(num_timesteps, dtype=float)
        self.pressure_loss = np.zeros(num_timesteps, dtype=float)
        self.pressure_loss_per_length = np.zeros(num_timesteps, dtype=float)
        self.flow_rate_per_borehole = float(ghe_data["design_volumetric_flow_rate_per_borehole_l_per_s"])

        pump_data = ghe_data.get("circulation_pump")
        self.circulation_pump = pump_data
        if pump_data is not None:
            self.pump_reference_pressure_drop = float(pump_data["reference_pressure_drop_pa"])
            self.pump_efficiency = float(pump_data["wire_to_water_efficiency_fraction"])
            self.pump_pressure_drop_multiplier = float(pump_data["pressure_drop_multiplier"])
            self.minimum_flow_fraction = float(pump_data["minimum_flow_fraction"])
        else:
            self.pump_reference_pressure_drop = 0.0
            self.pump_efficiency = 0.0
            self.pump_pressure_drop_multiplier = 0.0
            self.minimum_flow_fraction = 0.0

    @property
    def mass_flow_ghe_design(self) -> float:
        """Total GHE design mass flow from per-borehole L/s input."""
        return self.flow_rate_per_borehole / 1000.0 * self.fluid.rho * self.nbh

    def calc_pump_power(self) -> None:
        """Calculate local borefield/header circulation-pump power."""
        if self.circulation_pump is None:
            return

        design_flow = self.mass_flow_ghe_design
        if design_flow <= 0.0:
            self.pump_mass_flow.fill(0.0)
            self.P_ghe_cp.fill(0.0)
            return

        minimum_flow = self.minimum_flow_fraction * design_flow
        if np.any(self.m_ghe_array < -FLOW_TOLERANCE):
            raise ValueError(f"GHE '{self.ID}' received reverse flow in a unidirectional network.")
        network_flow = np.maximum(self.m_ghe_array, 0.0)
        self.pump_mass_flow[:] = np.maximum(network_flow, minimum_flow)
        pressure_drop = (
            self.pump_pressure_drop_multiplier
            * self.pump_reference_pressure_drop
            * (self.pump_mass_flow / design_flow) ** 2
        )
        self.P_ghe_cp[:] = self.pump_mass_flow * pressure_drop / (self.fluid.rho * self.pump_efficiency)

    def calc_pressure_loss(self) -> None:
        """Calculate BHResist pressure loss through one complete borehole flow path."""
        self.pressure_loss.fill(0.0)
        self.pressure_loss_per_length.fill(0.0)
        if self.nbh <= 0 or self.height is None or self.height <= 0.0:
            return

        total_flow = self.pump_mass_flow if self.circulation_pump is not None else np.abs(self.m_ghe_array)
        borehole_flow = total_flow / self.nbh
        current_ghe = self.ghe_manager.current_ghe
        if current_ghe is None:
            return
        calc_loss = current_ghe.bhe.calc_pressure_loss
        # Buffer views yield Python floats for BHResist without copying the hourly arrays.
        steps = zip(memoryview(borehole_flow), memoryview(self.t_mean), strict=True)
        self.pressure_loss[:] = np.fromiter(
            (calc_loss(flow, temperature) if flow != 0.0 else 0.0 for flow, temperature in steps),
            dtype=float,
            count=self.num_timesteps,
        )
        np.divide(self.pressure_loss, self.height, out=self.pressure_loss_per_length)

    def update_effective_mass_flow(self, network_flow: float, idx_timestep: int) -> float:
        """Apply local minimum recirculation without changing network flow."""
        if network_flow < -FLOW_TOLERANCE:
            raise ValueError(f"GHE '{self.ID}' received reverse flow in a unidirectional network.")
        effective_flow = max(network_flow, 0.0)
        if self.circulation_pump is not None:
            minimum_flow = self.minimum_flow_fraction * self.mass_flow_ghe_design
            effective_flow = max(effective_flow, minimum_flow)
            self.local_recirculation_flow[idx_timestep] = max(0.0, effective_flow - max(network_flow, 0.0))
        return effective_flow

    def design_new_ghe(self, load_profile=None, max_eft=None, min_eft=None):
        if not self.ghe_manager.is_sizable:
            self.ghe_designed = True
            self.ghe_manager.initialize_pre_designed_ghe()
            self.borefield_coordinates = self.ghe_manager.pre_designed_locations
        else:
            self.ghe_designed = True
            self.ghe_manager.max_eft = max_eft
            self.ghe_manager.min_eft = min_eft
            self.search, self.search_time, _ = self.ghe_manager.design_and_size_ghe(
                self.sizing_end_month, loads_override=load_profile
            )
            self.borefield_coordinates = self.ghe_manager.current_ghe.gFunction.bore_locations

    def update_ghe_design_desired_nbh(self, desired_nbh):
        if desired_nbh == 0:
            self.is_bypassed = True
            self.ghe_manager.current_ghe.nbh = 0
            self.nbh = 0
            self.borefield_coordinates = []
        else:
            self.ghe_designed = True
            self.is_bypassed = False
            self.ghe_manager.new_nbh_design(desired_nbh)
            self.borefield_coordinates = self.ghe_manager.current_ghe.gFunction.bore_locations

    def update_ghe_design_coordinate(self, new_coordinates):
        if len(new_coordinates) == 0:
            self.is_bypassed = True
            self.ghe_manager.current_ghe.nbh = 0
            self.nbh = 0
            self.borefield_coordinates = []
        else:
            self.ghe_designed = True
            self.ghe_manager.pre_designed_height = self.ghe_manager.max_height
            self.is_bypassed = False
            # Copy the layout so later edits to the caller's list cannot change the reported or rebuilt field.
            self.borefield_coordinates = deepcopy(new_coordinates)
            self.ghe_manager.pre_designed_locations = self.borefield_coordinates
            self.ghe_manager.initialize_pre_designed_ghe()

    def update_ghe_design_target_spacing(self, target_spacing):
        if self.ghe_manager.geom_type != DesignGeomType.ROWWISE:
            raise ValueError(
                '"update_ghe_design_target_spacing" can only be used on GHEs which have RowWisegeometric constraints.'
            )
        self.ghe_designed = True
        self.is_bypassed = False
        self.ghe_manager.new_ts_design(target_spacing)
        self.borefield_coordinates = self.ghe_manager.current_ghe.gFunction.bore_locations.tolist()

    def update_ghe_design_height(self, new_height):
        if self.is_bypassed:
            return
        field = self.ghe_manager.current_ghe
        # The physical length can change before the manager rebuilds the long-time curve.
        if (
            field is not None
            and new_height == self.ghe_manager.pre_designed_height == field.bhe.borehole.H
            and new_height in field.gFunction.g_lts
        ):
            return
        self.ghe_manager.pre_designed_height = new_height
        self.ghe_manager.initialize_pre_designed_ghe()

    def update_ghe_parameters(self):
        """Initialize district history and parameters using the field's computed response."""
        if not self.is_bypassed and not self.ghe_designed:
            raise ValueError("A GHE must be either pre-provided or designed before the parameters can be updated.")
        self.history_terms, self.total_values_ghe, self.q_ghe = (
            np.full(self.num_timesteps + 1, self.ghe_manager.soil.ugt, dtype=float),
            np.zeros(self.num_timesteps, dtype=float),
            np.zeros(self.num_timesteps, dtype=float),
        )
        if self.is_bypassed:
            return
        ghe_object = self.ghe_manager.current_ghe
        self.b = ghe_object.b_spacing
        self.height = ghe_object.bhe.borehole.H
        self.nbh = ghe_object.nbh

        b_over_h = self.b / self.height
        self.two_pi_k_recip = 1.0 / (TWO_PI * ghe_object.bhe.soil.k)
        self.g, _ = ghe_object.grab_g_function(b_over_h)
        self.ts = ghe_object.sts_response.t_s
        self.bh_effective_resist = ghe_object.bhe.calc_effective_borehole_resistance()
        self.dq = np.zeros(self.num_timesteps, dtype=float)
        self.dim_less_time = np.log((self.time_array[-1] - self.time_array[0:-1]) / (self.ts / SEC_IN_HR))
        self.gfunction_evals = self.g(self.dim_less_time)
        step_dim_less_time = np.log(self.time_differences / (self.ts / SEC_IN_HR))
        self.step_gfunction_evals = self.g(step_dim_less_time)
        self.c_n = self.calc_cn_constant()

        if self.load_method == "load_aggregation_hourly":
            self.aggregator.clear_history()
            lntts_agg = np.log(self.aggregator.response_ages / self.ts)
            self.g_agg = self.g(lntts_agg)

        self.t_in = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_mean = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_mix_out = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)
        self.t_out = np.full(self.num_timesteps, self.ghe_manager.soil.ugt, dtype=float)

    def calc_cn_constant(self):
        """
        Calculate C_n values for three GHEs based on their g-functions.

        Cn = 1 / (2 * pi * K_s) * g((tn - tn-1) / t_s) + R_b
        """
        c_n = self.step_gfunction_evals * self.two_pi_k_recip + self.bh_effective_resist

        return c_n

    def calc_history_term(self, idx_timestep):
        """
        Computes the history term H_n for this GHX at time index `i`.
        Updates self.total_values_ghe and self.H_n_ghe in place.
        """
        if idx_timestep == 0:
            raise IndexError("Timestep index error")
        # Compute contributions from all previous steps

        previous_load = self.q_ghe[idx_timestep - 2] if idx_timestep > 1 else 0.0
        if getattr(self, "load_method", "hourly") == "load_aggregation_hourly":
            if idx_timestep > IDX_COMPARISON_OFFSET_1:
                dt_sec = (self.time_array[idx_timestep - 1] - self.time_array[idx_timestep - 2]) * SEC_IN_HR
                self.aggregator.shift_and_add(previous_load, dt_sec, idx_timestep)
                dq_b = self.aggregator.get_step_changes()
                values = np.dot(dq_b * self.two_pi_k_recip, self.g_agg)
            else:
                self.aggregator.clear_history()
                values = 0.0

        elif idx_timestep > IDX_COMPARISON_OFFSET_1:
            prior_load = self.q_ghe[idx_timestep - 3] if idx_timestep > IDX_COMPARISON_OFFSET_2 else 0.0
            self.dq[idx_timestep - 2] = (previous_load - prior_load) * self.two_pi_k_recip
            if self.constant_time_step:  # Handles hourly (or other constant timesteps)
                values = np.dot(self.dq[0 : idx_timestep - 1], self.gfunction_evals[-idx_timestep:-1])
            else:  # Handles hybrid (or other uneven timesteps)
                gfunction_evals = self.g(
                    np.log(
                        (self.time_array[idx_timestep] - self.time_array[0 : idx_timestep - 1]) / (self.ts / SEC_IN_HR)
                    )
                )
                values = np.dot(self.dq[0 : idx_timestep - 1], gfunction_evals)
        else:
            values = 0

        self.total_values_ghe[idx_timestep - 1] = values

        # Positive q_ghe means heat transferred from the ground to the fluid.
        self.history_terms[idx_timestep] = (
            self.ghe_manager.soil.ugt
            - self.total_values_ghe[idx_timestep - 1]
            + (previous_load * self.two_pi_k_recip * self.step_gfunction_evals[idx_timestep - 1])
        )

        return self.history_terms[idx_timestep]

    def generate_matrix(
        self,
        _mass_bldg,
        mass_loop,
        _mass_loop_bldg,
        network_flow,
        mass_loop_ghe,
        idx_timestep,
        configuration,
        _method,
        *,
        thermal_flow,
    ):
        row_1 = np.zeros(self.matrix_size, dtype=np.float64)
        row_2 = np.zeros(self.matrix_size, dtype=np.float64)
        row_3 = np.zeros(self.matrix_size, dtype=np.float64)
        row_4 = np.zeros(self.matrix_size, dtype=np.float64)
        if self.is_bypassed:
            # If this ghe is bypassed q_ghe is 0 and the outgoing temperature is the same as the entering one.
            if configuration == CentralLoopType.ONEPIPE:
                row_1[self.row_index] = -1.0
                row_1[self.downstream_index] = 1.0

                row_2[self.row_index + 2] = 1.0

                row_3[self.row_index + 1] = 1.0
                row_3[self.row_index] = -1.0

                row_4[self.row_index + 3] = 1.0
                row_4[self.row_index] = -1.0

                rhs_1, rhs_2, rhs_3, rhs_4 = 0, 0, 0, 0

                rows = [row_1, row_2, row_3, row_4]
                rhs = [rhs_1, rhs_2, rhs_3, rhs_4]

            elif configuration == CentralLoopType.TWOPIPE:
                row_4[self.row_index] = -1.0
                if self.downstream_device.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                    row_4[self.downstream_index] = 1.0
                else:
                    row_4[self.downstream_device.inlet_index] = 1.0

                row_1[self.row_index + 2] = 1.0

                row_2[self.row_index + 1] = 1.0
                row_2[self.row_index] = -1.0

                row_3[self.row_index + 3] = 1.0
                row_3[self.row_index] = -1.0

                rhs_1, rhs_2, rhs_3, rhs_4 = 0, 0, 0, 0

                rows = [row_1, row_2, row_3, row_4]
                rhs = [rhs_1, rhs_2, rhs_3, rhs_4]

            else:
                raise ValueError(f"Unknown configuration: {configuration}")
        else:
            _ = self.calc_history_term(idx_timestep)
            if configuration == CentralLoopType.ONEPIPE:
                row_1[self.row_index] = (mass_loop - network_flow) * self.cp
                row_1[self.row_index + 3] = network_flow * self.cp
                row_1[self.downstream_index] = -mass_loop * self.cp

                row_2[self.row_index + 1] = 1
                row_2[self.row_index + 2] = self.c_n[idx_timestep - 1]

                row_3[self.row_index] = -1
                row_3[self.row_index + 1] = 2
                row_3[self.row_index + 3] = -1

                row_4[self.row_index] = thermal_flow * self.cp
                row_4[self.row_index + 2] = self.height * self.nbh
                row_4[self.row_index + 3] = -thermal_flow * self.cp

                rhs_1, rhs_2, rhs_3, rhs_4 = 0, self.history_terms[idx_timestep], 0, 0

                rows = [row_1, row_2, row_3, row_4]
                rhs = [rhs_1, rhs_2, rhs_3, rhs_4]

            elif configuration == CentralLoopType.TWOPIPE:
                row_1[self.row_index + 1] = 1
                row_1[self.row_index + 2] = -self.c_n[idx_timestep - 1]  # NB T think this should be minus ???

                row_2[self.row_index + 1] = 2
                row_2[self.inlet_index] = -1
                row_2[self.row_index + 3] = -1

                row_3[self.inlet_index] = thermal_flow * self.cp
                row_3[self.row_index + 3] = -thermal_flow * self.cp
                # q_ghe is positive when the borefield adds heat to the fluid,
                # so m*cp*(T_in - T_out) + H_total*q_ghe = 0.  Keep this sign
                # consistent with the one-pipe branch energy balance above.
                row_3[self.row_index + 2] = self.nbh * self.height

                row_4[self.inlet_index] = (mass_loop_ghe - network_flow) * self.cp
                row_4[self.row_index + 3] = network_flow * self.cp

                if self.downstream_device.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                    row_4[self.downstream_index] = -mass_loop_ghe * self.cp
                else:
                    row_4[self.downstream_device.inlet_index] = -mass_loop_ghe * self.cp
                rhs_1, rhs_2, rhs_3, rhs_4 = self.history_terms[idx_timestep], 0, 0, 0

                rows = [row_1, row_2, row_3, row_4]
                rhs = [rhs_1, rhs_2, rhs_3, rhs_4]

            else:
                raise ValueError(f"Unknown configuration: {configuration}")
        return rows, rhs

    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        row_index = self.row_index
        self.q_ghe[idx_timestep - 1] = x_vector[row_index + 2]
        if detailed:
            if self.loop_config == CentralLoopType.TWOPIPE:
                self.t_in[idx_timestep - 1] = x_vector[self.inlet_index]
                if self.downstream_device.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                    self.t_mix_out[idx_timestep - 1] = x_vector[self.downstream_index]
                else:
                    self.t_mix_out[idx_timestep - 1] = x_vector[self.downstream_device.inlet_index]
                self.t_mean[idx_timestep - 1] = x_vector[row_index + 1]
                self.t_out[idx_timestep - 1] = x_vector[row_index + 3]

            else:
                self.t_in[idx_timestep - 1] = x_vector[row_index]
                self.t_mix_out[idx_timestep - 1] = x_vector[self.downstream_index]
                self.t_mean[idx_timestep - 1] = x_vector[row_index + 1]
                self.t_out[idx_timestep - 1] = x_vector[row_index + 3]


class Building(BaseSimComp):
    MATRIX_ROWS = 1

    def __init__(
        self,
        bldg_id: str,
        bldg_data: dict,
        hp_data: dict,
        tg,
        fluid: Fluid,
        loop_config: CentralLoopType,
        network_type: NetworkType,
        num_timesteps: int,
        constant_cop=False,
        load_method: str = "hourly",
        external_loads: dict | None = None,
    ):
        super().__init__()
        self.name = bldg_id
        self.ID = bldg_id
        self.comp_type = SimCompType.BUILDING
        self.matrix_size: int | None = None
        self.cp: float | None = None
        self.constant_cop = constant_cop
        if constant_cop:
            self.loads = None

        self.fluid = fluid
        self.loop_config = loop_config
        self.network_type = network_type
        self.matrix_rows = 2 if loop_config == CentralLoopType.TWOPIPE else 1
        combined_source = get_combined_load_source(bldg_id, bldg_data)
        heating_source = bldg_data.get("heating_load_source", combined_source)
        cooling_source = bldg_data.get("cooling_load_source", combined_source)
        self.heating_exists = heating_source is not None
        self.cooling_exists = cooling_source is not None
        self.num_timesteps = num_timesteps
        self.sim_years = num_timesteps // HOURS_IN_YEAR

        self.max_eft: float | None = bldg_data.get("maximum_entering_fluid_temperature_c")
        self.min_eft: float | None = bldg_data.get("minimum_entering_fluid_temperature_c")
        self.heating_cop_evaluation_temperature = bldg_data.get("heating_cop_evaluation_temperature_c")
        self.cooling_cop_evaluation_temperature = bldg_data.get("cooling_cop_evaluation_temperature_c")

        self.heating_fixed_cop: float | None = None
        self.heating_fixed_pressure_drop: float | None = None
        self.heating_fixed_pump_efficiency: float | None = None
        self.hp_htg: HPmodel
        self.heating_mode = 0
        if heating_source is not None:
            if self.constant_cop and "heat_pump_cop" in heating_source:
                self.heating_fixed_cop = heating_source["heat_pump_cop"]
                self.heating_fixed_pressure_drop = heating_source.get("design_pressure_drop_pa")
                self.heating_fixed_pump_efficiency = heating_source.get("pump_efficiency_fraction")
                self.heating_mode = 1
                self.heating_cp_offset_reciprocal = None
            else:
                hp_htg_name = heating_source["heat_pump_id"]
                hp_htg_data = hp_data[hp_htg_name]
                self.hp_htg = HPmodel(hp_htg_name, hp_htg_data, tg)
                self.heating_mode = 2
                self.heating_data = (
                    self.hp_htg.c1_htg,
                    self.hp_htg.c2_htg,
                    self.hp_htg.c3_htg,
                    self.hp_htg.heating_min_temp,
                    self.hp_htg.heating_max_temp,
                )
                self.heating_ratio_data = (
                    self.hp_htg.a_htg,
                    self.hp_htg.b_htg,
                    self.hp_htg.c_htg,
                    self.hp_htg.heating_min_temp,
                    self.hp_htg.heating_max_temp,
                )
                self.heating_m_flow_single_hp = self.hp_htg.m_flow_single_hp

        self.cooling_fixed_cop: float | None = None
        self.cooling_fixed_pressure_drop: float | None = None
        self.cooling_fixed_pump_efficiency: float | None = None
        self.hp_clg: HPmodel
        self.cooling_mode = 0
        if cooling_source is not None:
            if self.constant_cop and "heat_pump_cop" in cooling_source:
                self.cooling_fixed_cop = cooling_source["heat_pump_cop"]
                self.cooling_fixed_pressure_drop = cooling_source.get("design_pressure_drop_pa")
                self.cooling_fixed_pump_efficiency = cooling_source.get("pump_efficiency_fraction")
                self.cooling_mode = 1
                self.cooling_cp_offset_reciprocal = None
            else:
                hp_clg_name = cooling_source["heat_pump_id"]
                hp_clg_data = hp_data[hp_clg_name]
                self.hp_clg = HPmodel(hp_clg_name, hp_clg_data, tg)
                self.cooling_mode = 2
                self.cooling_data = (
                    self.hp_clg.c1_clg,
                    self.hp_clg.c2_clg,
                    self.hp_clg.c3_clg,
                    self.hp_clg.cooling_min_temp,
                    self.hp_clg.cooling_max_temp,
                )
                self.cooling_ratio_data = (
                    self.hp_clg.a_clg,
                    self.hp_clg.b_clg,
                    self.hp_clg.c_clg,
                    self.hp_clg.cooling_min_temp,
                    self.hp_clg.cooling_max_temp,
                )
                self.cooling_m_flow_single_hp = self.hp_clg.m_flow_single_hp

        if load_method in ("hourly", "load_aggregation_hourly"):
            heating, cooling = get_building_loads(bldg_id, bldg_data)
            self.htg_vals = np.tile(heating, self.sim_years)
            self.clg_vals = np.tile(cooling, self.sim_years)

        elif load_method == "hybrid":
            if external_loads is None:
                raise ValueError(f"Hybrid loads missing for building '{bldg_id}'")

            self.htg_vals = np.array(
                external_loads.get("q_htg", np.zeros(self.num_timesteps))[1:],
                dtype=float,
            )
            self.clg_vals = np.array(
                external_loads.get("q_clg", np.zeros(self.num_timesteps))[1:],
                dtype=float,
            )

            if len(self.htg_vals) != self.num_timesteps or len(self.clg_vals) != self.num_timesteps:
                raise ValueError(f"Hybrid load length mismatch for building '{bldg_id}'")

        else:
            raise ValueError(f"Unknown load_method: {load_method}")

        self.q_net = self.htg_vals - self.clg_vals
        self.t_in = np.full(self.num_timesteps, tg, dtype=float)
        self.t_out = np.full(self.num_timesteps, tg, dtype=float)
        self.m_flow = np.zeros(self.num_timesteps, dtype=float)
        self.m_flow_htg = np.zeros(self.num_timesteps, dtype=float)
        self.m_flow_clg = np.zeros(self.num_timesteps, dtype=float)
        self.power_hp_htg = np.zeros(self.num_timesteps, dtype=float)
        self.power_hp_clg = np.zeros(self.num_timesteps, dtype=float)
        self.power_hp_tot = np.zeros(self.num_timesteps, dtype=float)
        self.cop_hp_htg = np.zeros(self.num_timesteps, dtype=float)
        self.cop_hp_clg = np.zeros(self.num_timesteps, dtype=float)
        self.required_plr_hp_htg = np.zeros(self.num_timesteps, dtype=float)
        self.required_plr_hp_clg = np.zeros(self.num_timesteps, dtype=float)
        self.power_circ_pump = np.zeros(self.num_timesteps, dtype=float)
        self.pressure_loss = np.zeros(self.num_timesteps, dtype=float)
        self.q_ext = None
        self.q_rej = None
        self.mass_bldg = 0.0
        self.q_net_c = self.clg_vals - self.htg_vals
        self.mass_bldg_array = np.zeros(num_timesteps, dtype=float)

    def generate_ghe_load_estimate(self, ugt, beta=0.1):
        self.generate_constant_cop_loads(ugt, beta=beta)
        return self.loads

    def update_cp(self, new_cp):
        self.cp = new_cp
        if self.cooling_mode == 1:
            self.cooling_cp_offset_reciprocal = 1 / (self.cp * SIMULATION_OPERATING_TEMPERATURE_DIFFERENCE)
        if self.heating_mode == 1:
            self.heating_cp_offset_reciprocal = 1 / (self.cp * SIMULATION_OPERATING_TEMPERATURE_DIFFERENCE)

    def get_excess_temperature(self) -> float | None:
        """Return the largest signed excess across this building's configured EFT limits."""
        if self.constant_cop:
            self.heat_transfers_calced = False
        excesses = []
        if self.max_eft is not None:
            excesses.append(np.max(self.t_in) - self.max_eft)
        if self.min_eft is not None:
            excesses.append(self.min_eft - np.min(self.t_in))
        return max(excesses, default=None)

    def calc_mass_flow_rate(self, t_in, idx_timestep):
        heating_mode = self.heating_mode
        htg_val = abs(self.htg_vals[idx_timestep])
        if heating_mode == 0:
            cap_htg = 0.0
            m_single_hp_htg = 0.0
        elif heating_mode == 1:
            cap_htg = htg_val
            m_single_hp_htg = cap_htg * self.heating_cp_offset_reciprocal
        else:
            cap_htg = self.hp_htg.heating_capacity(t_in)
            m_single_hp_htg = self.heating_m_flow_single_hp

        cooling_mode = self.cooling_mode
        clg_val = abs(self.clg_vals[idx_timestep])
        if cooling_mode == 0:
            cap_clg = 0.0
            m_single_hp_clg = 0.0
        elif cooling_mode == 1:
            cap_clg = clg_val
            m_single_hp_clg = cap_clg * self.cooling_cp_offset_reciprocal
        else:
            cap_clg = self.hp_clg.cooling_capacity(t_in)
            m_single_hp_clg = self.cooling_m_flow_single_hp

        required_plr_htg = htg_val / cap_htg if cap_htg != 0 else 0.0
        required_plr_clg = clg_val / cap_clg if cap_clg != 0 else 0.0

        self.required_plr_hp_htg[idx_timestep] = required_plr_htg
        self.required_plr_hp_clg[idx_timestep] = required_plr_clg
        self.m_flow_htg[idx_timestep] = required_plr_htg * m_single_hp_htg
        self.m_flow_clg[idx_timestep] = required_plr_clg * m_single_hp_clg
        mass_flow_bldg = max(self.m_flow_htg[idx_timestep], self.m_flow_clg[idx_timestep])
        self.m_flow[idx_timestep] = mass_flow_bldg
        return mass_flow_bldg

    def calc_r1_r2(self, t_in, idx_timestep):
        """
        Calculate r1 and r2 for this building based on entering fluid temperature and HP coefficients.
        """

        cooling_intercept = 0.0
        cooling_slope = 0.0
        heating_intercept = 0.0
        heating_slope = 0.0

        # Extract loads
        heating_load = self.htg_vals[idx_timestep]
        cooling_load = self.clg_vals[idx_timestep]

        # Heating calculations
        if self.heating_exists:
            heating_slope = self.hp_htg.heating_ratio_slope(t_in)
            ratio_htg = self.hp_htg.heating_ratio(t_in)
            heating_intercept = ratio_htg - heating_slope * t_in

        # Cooling calculations
        if self.cooling_exists:
            cooling_slope = self.hp_clg.cooling_ratio_slope(t_in)
            ratio_clg = self.hp_clg.cooling_ratio(t_in)
            cooling_intercept = ratio_clg - cooling_slope * t_in

        # Final arrays
        r1 = cooling_slope * cooling_load - heating_slope * heating_load
        r2 = cooling_intercept * cooling_load - heating_intercept * heating_load

        return r1, r2

    def generate_constant_cop_loads(self, ugt, beta=0.1):
        self.loads = np.zeros(self.num_timesteps, dtype=float)
        if self.cooling_exists:
            if self.cooling_fixed_cop is not None:
                q_rej_ratio = 1 + 1.0 / self.cooling_fixed_cop
            else:
                cooling_temp = self.cooling_cop_evaluation_temperature
                if cooling_temp is None:
                    cooling_temp = constant_cop_temperature(ugt, SIMULATION_CONSTANT_COP_COOLING_OFFSET, beta)
                q_rej_ratio = self.hp_clg.cooling_ratio(cooling_temp)
                if self.constant_cop:
                    self.power_hp_clg = self.clg_vals * (q_rej_ratio - 1)
            self.loads -= q_rej_ratio * self.clg_vals
        if self.heating_exists:
            if self.heating_fixed_cop is not None:
                q_extr_ratio = 1 - 1.0 / self.heating_fixed_cop
            else:
                heating_temp = self.heating_cop_evaluation_temperature
                if heating_temp is None:
                    heating_temp = constant_cop_temperature(ugt, -SIMULATION_CONSTANT_COP_HEATING_OFFSET, beta)
                q_extr_ratio = self.hp_htg.heating_ratio(heating_temp)
                if self.constant_cop:
                    self.power_hp_htg = self.htg_vals * (1 - q_extr_ratio)
            self.loads += q_extr_ratio * self.htg_vals

    def generate_matrix_constant_cop(self, mass_bldg, mass_loop, mass_loop_bldg, idx_timestep, configuration):
        if configuration == CentralLoopType.ONEPIPE:
            row = np.zeros(self.matrix_size, dtype=float)
            row[self.row_index] = mass_loop * self.cp
            row[self.downstream_index] = -mass_loop * self.cp
            rhs = self.loads[idx_timestep]
            return [row], [rhs]
        elif configuration == CentralLoopType.TWOPIPE:
            row1 = np.zeros(self.matrix_size)
            row2 = np.zeros(self.matrix_size)

            if mass_bldg == 0:
                row1[self.inlet_index] = 1
                row1[self.row_index + 1] = -1
            else:
                row1[self.inlet_index] = mass_bldg * self.cp
                row1[self.row_index + 1] = -mass_bldg * self.cp

            row2[self.row_index] = (mass_loop_bldg - mass_bldg) * self.cp
            row2[self.row_index + 1] = mass_bldg * self.cp
            row2[self.downstream_index] = -mass_loop_bldg * self.cp

            rhs1, rhs2 = self.loads[idx_timestep], 0

            rows = [row1, row2]
            rhs = [rhs1, rhs2]

            return rows, rhs
        else:
            raise ValueError(f"Unknown configuration: {configuration}")

    def generate_matrix(
        self, mass_bldg, mass_loop, mass_loop_bldg, _mass_flow_ghe, _mass_loop_ghe, idx_timestep, configuration, _method
    ):
        if self.constant_cop:
            return self.generate_matrix_constant_cop(
                mass_bldg, mass_loop, mass_loop_bldg, idx_timestep - 1, configuration
            )
        else:
            t_in_idx = 0 if idx_timestep == 1 else idx_timestep - 2
            t_in = self.t_in[t_in_idx]
            r1, r2 = self.calc_r1_r2(t_in, idx_timestep - 1)
            if configuration == CentralLoopType.ONEPIPE:
                row = np.zeros(self.matrix_size, dtype=float)
                row[self.row_index] = 1 + r1 / (mass_loop * self.cp)
                row[self.downstream_index] = -1
                rhs = -r2 / (mass_loop * self.cp)
                return [row], [rhs]
            elif configuration == CentralLoopType.TWOPIPE:
                row1 = np.zeros(self.matrix_size)
                row2 = np.zeros(self.matrix_size)

                if mass_bldg == 0:
                    row1[self.inlet_index] = 1
                    row1[self.row_index + 1] = -1
                else:
                    row1[self.inlet_index] = r1 + mass_bldg * self.cp
                    row1[self.row_index + 1] = -mass_bldg * self.cp

                row2[self.row_index] = (mass_loop_bldg - mass_bldg) * self.cp
                row2[self.row_index + 1] = mass_bldg * self.cp
                row2[self.downstream_index] = -mass_loop_bldg * self.cp

                rhs1, rhs2 = -r2, 0

                rows = [row1, row2]
                rhs = [rhs1, rhs2]

                return rows, rhs

            else:
                raise ValueError(f"Unknown configuration: {configuration}")

    def update_post_solve(self, x_vector, idx_timestep, _configuration=None, detailed=True):
        if self.loop_config == CentralLoopType.TWOPIPE:
            self.t_in[idx_timestep - 1] = x_vector[self.inlet_index]
            if detailed:
                self.t_out[idx_timestep - 1] = x_vector[self.row_index + 1]

        else:
            self.t_in[idx_timestep - 1] = x_vector[self.row_index]
            if detailed:
                self.t_out[idx_timestep - 1] = x_vector[self.downstream_index]

    def calc_energy(self):
        """Calculate energy consumption of the heat pump system."""

        if self.cooling_exists:
            if self.cooling_fixed_cop is not None:
                self.power_hp_clg = np.abs(self.clg_vals / self.cooling_fixed_cop)
            elif not self.constant_cop:
                ratio_clg = self.hp_clg.cooling_ratio(self.t_in)
                self.power_hp_clg = np.abs(self.clg_vals * (ratio_clg - 1))

        if self.heating_exists:
            if self.heating_fixed_cop is not None:
                self.power_hp_htg = self.htg_vals / self.heating_fixed_cop
            elif not self.constant_cop:
                ratio_htg = self.hp_htg.heating_ratio(self.t_in)
                self.power_hp_htg = self.htg_vals * (1 - ratio_htg)

        self.power_hp_tot = self.power_hp_clg + self.power_hp_htg
        self.cop_hp_htg = np.divide(
            self.htg_vals,
            self.power_hp_htg,
            out=np.zeros_like(self.htg_vals),
            where=self.power_hp_htg != 0.0,
        )
        self.cop_hp_clg = np.divide(
            self.clg_vals,
            self.power_hp_clg,
            out=np.zeros_like(self.clg_vals),
            where=self.power_hp_clg != 0.0,
        )

        heating_governs = (self.m_flow_htg >= self.m_flow_clg) & (self.m_flow_htg > 0.0)
        cooling_governs = self.m_flow_clg > self.m_flow_htg
        heating_hydraulics = self._mode_hydraulics(heating=True)
        cooling_hydraulics = self._mode_hydraulics(heating=False)
        self.pressure_loss.fill(0.0)
        if heating_hydraulics is not None:
            self.pressure_loss[heating_governs] = heating_hydraulics[0]
        if cooling_hydraulics is not None:
            self.pressure_loss[cooling_governs] = cooling_hydraulics[0]

        # One-pipe buildings have local circulation pumps. Two-pipe building
        # flow is provided by the network pump and is accounted for separately.
        self.power_circ_pump.fill(0.0)
        if self.network_type != NetworkType.ONE_PIPE:
            return

        if heating_hydraulics is not None:
            self.power_circ_pump[heating_governs] = (
                self.m_flow[heating_governs]
                / (self.fluid.rho * heating_hydraulics[1])
                * self.pressure_loss[heating_governs]
            )
        if cooling_hydraulics is not None:
            self.power_circ_pump[cooling_governs] = (
                self.m_flow[cooling_governs]
                / (self.fluid.rho * cooling_hydraulics[1])
                * self.pressure_loss[cooling_governs]
            )

    def _mode_hydraulics(self, heating: bool) -> tuple[float, float] | None:
        """Return (design pressure loss, pump efficiency) for a mode, or None if not configured."""
        if heating:
            if not self.heating_exists:
                return None
            if self.heating_fixed_cop is None:
                return self.hp_htg.design_pressure_loss, self.hp_htg.pump_efficiency
            if self.heating_fixed_pressure_drop is None or self.heating_fixed_pump_efficiency is None:
                return None
            return self.heating_fixed_pressure_drop, self.heating_fixed_pump_efficiency

        if not self.cooling_exists:
            return None
        if self.cooling_fixed_cop is None:
            return self.hp_clg.design_pressure_loss, self.hp_clg.pump_efficiency
        if self.cooling_fixed_pressure_drop is None or self.cooling_fixed_pump_efficiency is None:
            return None
        return self.cooling_fixed_pressure_drop, self.cooling_fixed_pump_efficiency

    def equipment_pressure_loss(self, index: int) -> float:
        """Return the operating mode's loss for the two-pipe station pump."""
        if self.m_flow[index] == 0.0:
            return 0.0
        hydraulics = self._mode_hydraulics(heating=self.m_flow_htg[index] >= self.m_flow_clg[index])
        return hydraulics[0] if hydraulics is not None else 0.0


class DesignUnmetError(ValueError):
    """No district design meets the building temperature limits, and a field does not allow continuing."""


def design_unmet_fields_message(field_names: list[str], alternative: str) -> str:
    fields = ", ".join(field_names)
    verb = "sets" if len(field_names) == 1 else "set"
    return (
        f"Sizing stopped because {fields} {verb} design.continue_if_design_unmet to false. Allow more or deeper "
        f"boreholes or relax the limits, or set continue_if_design_unmet to true to report {alternative}."
    )


class GHEHPSystem:
    # Parametric studies compare every design before applying continue_if_design_unmet.
    apply_continue_if_design_unmet = True

    total_loads: np.ndarray[tuple[int], np.dtype[np.float64]]
    nbh_selections: list[str]
    excess_temperatures: list[float]
    coordinate_locations: dict[int, dict[str, Any]]
    nbh_values: list[int]
    total_drilling_values: list[float]
    objective_function_values: list[float]
    borehole_heights: list[float]
    previous_objective_function_evaluations: dict[str, dict[str, int | float]]
    guess_idx: int
    sample_rate: int

    def __init__(self, f_path_json: Path, initialization_dict: (dict | None) = None):
        self.components: list = []  # Will hold Building, GHX, SourceSinkHeatExchanger, Isolated/CoupledHorizontalPipe
        self.matrix_size = 0
        self.number_of_simulations = 0

        json_data = load_input_file(f_path_json) if initialization_dict is None else initialization_dict
        validate_sizing_load_sources(json_data)
        network_data = json_data["network"]
        self.network_type = NetworkType(network_data["type"])
        self.network_mass_flow_control = network_data.get("mass_flow_control", {})
        self.loop_config = CentralLoopType.NETWORK
        self.network_graph: NetworkGraph = compile_network(network_data, component_type_map(json_data), json_data)
        sim_controls = json_data["simulation_control"]
        self.sim_years = sim_controls["simulation_years"]
        self.search_method = sim_controls["search_method"]
        self.constant_cop = sim_controls["constant_cop"]
        self.exhaustive_search = sim_controls["exhaustive_search"]
        self.num_timesteps = self.sim_years * HOURS_IN_YEAR
        self.total_loads = np.zeros(self.num_timesteps, dtype=float)
        self.nbh_selections = []
        self.excess_temperatures = []
        self.coordinate_locations = {}
        self.nbh_values = []
        self.total_drilling_values = []
        self.objective_function_values = []
        self.borehole_heights = []
        self.previous_objective_function_evaluations = {}
        self.guess_idx = -1

        if self.search_method in ("global_bupcrs", "global_bupcrs_br"):
            self.domain: list[list[list[tuple[float, float]]]] = [[[]]]
            self.field_descriptors: list[str] = []
            if self.exhaustive_search:
                self.sample_rate = 100
            if self.search_method == "global_bupcrs":
                self.remove_boreholes = False
            else:
                self.remove_boreholes = True
        elif self.search_method == "global_rowwise":
            if self.exhaustive_search:
                self.sample_rate = 100
        elif self.search_method == "nelder_mead":
            self.penalty_baseline: float = 0.0
            self.number_of_restarts: int = 1
            self.excess_temperature_tolerance: float = 1e-1
            self.nbh_bounds: list[list[float]] = []
            self.angles: list[float] = []
            self.nbh_vectors: list[str] = []
            if self.exhaustive_search:
                self.sample_rate = 5
        elif self.search_method == "simulation_only":
            pass
        else:
            raise ValueError("Given search method not recognized.")

        if self.search_method in ("global_rowwise", "nelder_mead"):
            self.max_iter: int = 50

        fluid_data = json_data["fluid"]
        heat_pump_data = json_data.get("heat_pumps", {})
        building_data = json_data.get("buildings", {})
        ghe_data = json_data.get("ground_heat_exchangers", {})
        soil_data = json_data["soil"]
        hx_data = json_data.get("source_sink_heat_exchangers", {})
        if hx_data and self.network_type != NetworkType.ONE_PIPE:
            raise ValueError(
                "The canonical network solver only supports source/sink heat exchangers in one-pipe networks."
            )

        station_ids = [station["component_id"] for station in network_data["stations"]]
        station_names = set(station_ids)
        horizontal_ids = [
            segment["thermal_model_id"] for segment in network_data["segments"] if "thermal_model_id" in segment
        ]

        horiz_data = json_data.get("horizontal_piping", {})
        ugt_data = soil_data.get("ground_temperature_model", {})

        self.use_horizontal = json_data["simulation_control"]["horizontal_simulation_considered"]

        if self.use_horizontal and horiz_data and not ugt_data:
            raise ValueError("A 'soil.ground_temperature_model' block is required when simulating horizontal piping.")

        horiz_axes = {}
        if self.use_horizontal and horiz_data:
            try:
                with resources.files("ghedesigner.ghe").joinpath(HORZ_LIBRARY_FILENAME).open("rb") as f:
                    lib_data = json.load(f)
                table_single = lib_data["table_single"]
                table_parallel = lib_data["table_parallel"]
                horiz_axes = lib_data["axes"]
            except FileNotFoundError:
                raise FileNotFoundError(
                    "The interpolation library 'unified_horizontal_library.pkl' is required for horizontal"
                    " simulation but was not found in the installed package."
                )

        self.fluid = Fluid(
            fluid_name=fluid_data["fluid_type"],
            percent=fluid_data["concentration_percent"],
            temperature=fluid_data["property_evaluation_temperature_c"],
        )
        self.cp = self.fluid.cp
        tg = soil_data["undisturbed_ground_temperature_c"]

        self.sim_years = json_data["simulation_control"]["simulation_years"]
        self.load_method = json_data["simulation_control"]["load_method"].lower()

        self.horiz_segments = json_data["simulation_control"]["horizontal_segments"]
        if isinstance(self.horiz_segments, bool) or not isinstance(self.horiz_segments, int) or self.horiz_segments < 1:
            raise ValueError("horizontal_segments must be a positive integer.")

        self.hybrid_load_data: dict[str, dict[str, list[float]]] = {}
        reference_id = None
        reference_manager = None

        if self.load_method in ("hourly", "load_aggregation_hourly"):
            self.time_array = np.arange(self.sim_years * HOURS_IN_YEAR + 1, dtype=float)
            self.num_timesteps = len(self.time_array) - 1
        elif self.load_method == "hybrid":
            processor = ProcessLoads()
            processor.read_data_from_json_file(json_data)
            processor.read_hp_load_from_json(json_data)
            # Hybrid loads set the district time grid before GHX components can be built.
            # A fixed reference field can already be initialized and reused by its GHX.
            reference_id = processor.reference_ghe_name
            reference_field = None
            if "fixed_borefield" in ghe_data[reference_id]:
                reference_manager = _district_ghe_manager(ghe_data[reference_id], soil_data, self.fluid)
                reference_field = reference_manager.initialize_pre_designed_ghe()
            self.hybrid_load_data = processor.run_hybrid_pipeline(reference_field)

            first_bldg = next(iter(self.hybrid_load_data))
            self.time_array = (np.array(self.hybrid_load_data[first_bldg]["time"], dtype=float)).flatten()
            self.num_timesteps = len(self.time_array) - 1
            # self.time_array = (np.insert(self.time_array, 0, 0)).flatten()
        else:
            raise ValueError(f"Unknown load_method: {self.load_method}")

        self.time_step_params = timestep_params_generator(self.time_array)

        # get needed buildings
        buildings = []
        for this_building_id, this_bldg_data in building_data.items():
            if this_building_id in station_names:
                external_loads: dict[str, list[float]] = {}
                if self.load_method == "hybrid":
                    external_loads = self.hybrid_load_data[this_building_id]

                this_bldg = Building(
                    this_building_id,
                    this_bldg_data,
                    heat_pump_data,
                    tg,
                    self.fluid,
                    self.loop_config,
                    self.network_type,
                    self.num_timesteps,
                    constant_cop=self.constant_cop,
                    load_method=self.load_method,
                    external_loads=external_loads,
                )
                buildings.append(this_bldg)

        self.num_buildings = len(buildings)
        self.buildings = buildings

        heat_exchangers = []
        for this_hx_id, this_hx_data in hx_data.items():
            if this_hx_id in station_names:
                this_hx = SourceSinkHeatExchanger(this_hx_id, this_hx_data, tg, self.num_timesteps)
                this_hx.cp = self.cp
                heat_exchangers.append(this_hx)

        self.num_heat_exchangers = len(heat_exchangers)
        self.heat_exchangers = heat_exchangers

        # cp = self.fluid.cp

        ground_heat_exchangers = []
        for ghx_id, ghx_item_data in ghe_data.items():
            if ghx_id in station_names:
                this_ghx = GHX(
                    ghx_id,
                    ghx_item_data,
                    soil_data,
                    self.fluid,
                    self.loop_config,
                    self.num_timesteps,
                    self.time_array,
                    self.time_step_params,
                    load_method=self.load_method,
                    prepared_manager=reference_manager if ghx_id == reference_id else None,
                )
                self.cp = this_ghx.cp
                ground_heat_exchangers.append(this_ghx)

        self.num_ghx = len(ground_heat_exchangers)
        self.ground_heat_exchangers = ground_heat_exchangers
        self.sizable_ground_heat_exchangers = []
        for ghe in self.ground_heat_exchangers:
            if ghe.ghe_manager.is_sizable:
                self.sizable_ground_heat_exchangers.append(ghe)

        self.matrix_size = (
            sum(ghx.matrix_rows for ghx in ground_heat_exchangers)
            + sum(building.matrix_rows for building in buildings)
            + SourceSinkHeatExchanger.MATRIX_ROWS * self.num_heat_exchangers
        )

        self.nbh_total: int = sum([x.nbh for x in ground_heat_exchangers]) if ground_heat_exchangers is not None else 0
        self.num_ghx = len(ground_heat_exchangers)

        # Helper function to snap to nearest table grid value
        def get_nearest(value, array):
            idx = (np.abs(array - value)).argmin()
            # Cast the NumPy float back to a native Python float
            return float(array[idx])

        def get_nearest_beta_key(table, beta, beta_index, fixed_parameters):
            candidates = []
            for key in table:
                parameters = tuple(float(value) for value in key.split("_"))
                if all(isclose(parameters[index], target) for index, target in fixed_parameters):
                    candidates.append((abs(parameters[beta_index] - beta), key))
            if not candidates:
                raise ValueError("The horizontal response library has no case for the selected pipe parameters.")
            return min(candidates)[1]

        self.network_branch_by_horizontal_id: dict[str, NetworkBranch] = {}
        isolated_pipes = []
        coupled_pipes_dict = {}

        if self.use_horizontal:
            self.network_branch_by_horizontal_id, partners = horizontal_thermal_connections(
                self.network_graph, horiz_data
            )
            # PASS 1: Build the components
            for h_id in horizontal_ids:
                h_data = horiz_data[h_id]
                is_coupled = "coupled_to_id" in h_data
                h_soil = Soil(
                    k=soil_data["thermal_conductivity_w_per_m_k"],
                    rho_cp=soil_data["volumetric_heat_capacity_j_per_m3_k"],
                    ugt=soil_data["undisturbed_ground_temperature_c"],
                )
                h_pipe = Pipe.init_single_u_tube(
                    inner_diameter=h_data["pipe"]["inner_diameter_m"],
                    outer_diameter=h_data["pipe"]["outer_diameter_m"],
                    shank_spacing=0.0,
                    roughness=h_data["pipe"]["surface_roughness_m"],
                    conductivity=h_data["pipe"]["thermal_conductivity_w_per_m_k"],
                    rho_cp=h_data["pipe"]["volumetric_heat_capacity_j_per_m3_k"],
                )

                r_pipe = calc_pipe_wall_resistance(h_pipe)
                beta = r_pipe * (TWO_PI * h_soil.k)

                target_d = get_nearest(h_data["trench_depth_m"], np.array(horiz_axes["depths"], dtype=float))
                target_r = get_nearest(h_pipe.r_out, np.array(horiz_axes["radii"], dtype=float))
                target_k = get_nearest(h_soil.k, np.array(horiz_axes["soil_ks"], dtype=float))

                this_horiz: IsolatedHorizontalPipe | CoupledHorizontalPipe
                if not is_coupled:
                    response_key = get_nearest_beta_key(
                        table_single,
                        beta,
                        beta_index=1,
                        fixed_parameters=((0, target_d), (2, target_r), (3, target_k)),
                    )
                    q_prime_data = table_single[response_key]
                    q_prime_interp = interpolate.interp1d(
                        q_prime_data["x"], q_prime_data["y"], kind="cubic", fill_value="extrapolate"
                    )

                    this_horiz = IsolatedHorizontalPipe(
                        name=h_id,
                        length=self.network_branch_by_horizontal_id[h_id].length,
                        num_segments=self.horiz_segments,
                        pipe=h_pipe,
                        soil=h_soil,
                        fluid=self.fluid,
                        num_timesteps=len(self.time_array),
                        time_array=self.time_array,
                        q_prime_interp=q_prime_interp,
                        beta=beta,
                        ugt_avg=soil_data["undisturbed_ground_temperature_c"],
                        ugt_amp1=ugt_data["annual_temperature_amplitude_c"],
                        ugt_phase1=ugt_data["annual_phase_lag_days"],
                        ugt_amp2=ugt_data["semiannual_temperature_amplitude_c"],
                        ugt_phase2=ugt_data["semiannual_phase_lag_days"],
                        depth=h_data["trench_depth_m"],
                        time_step_params=self.time_step_params,
                        load_method=self.load_method,
                    )
                    this_horiz.comp_type = SimCompType.ISOLATED_HORIZONTAL_PIPE
                    isolated_pipes.append(this_horiz)

                else:
                    target_b = get_nearest(h_data["spacing_m"], np.array(horiz_axes["spacings"], dtype=float))
                    response_key = get_nearest_beta_key(
                        table_parallel,
                        beta,
                        beta_index=2,
                        fixed_parameters=((0, target_d), (1, target_b), (3, target_r), (4, target_k)),
                    )
                    q_prime_data = table_parallel[response_key]
                    q_prime_even = interpolate.interp1d(
                        q_prime_data["x1"], q_prime_data["y1"], kind="cubic", fill_value="extrapolate"
                    )
                    q_prime_odd = interpolate.interp1d(
                        q_prime_data["x2"], q_prime_data["y2"], kind="cubic", fill_value="extrapolate"
                    )

                    this_horiz = CoupledHorizontalPipe(
                        name=h_id,
                        length=self.network_branch_by_horizontal_id[h_id].length,
                        num_segments=self.horiz_segments,
                        pipe=h_pipe,
                        soil=h_soil,
                        fluid=self.fluid,
                        num_timesteps=len(self.time_array),
                        time_array=self.time_array,
                        q_prime_even_interp=q_prime_even,
                        q_prime_odd_interp=q_prime_odd,
                        beta=beta,
                        ugt_avg=soil_data["undisturbed_ground_temperature_c"],
                        ugt_amp1=ugt_data["annual_temperature_amplitude_c"],
                        ugt_phase1=ugt_data["annual_phase_lag_days"],
                        ugt_amp2=ugt_data["semiannual_temperature_amplitude_c"],
                        ugt_phase2=ugt_data["semiannual_phase_lag_days"],
                        depth=h_data["trench_depth_m"],
                        time_step_params=self.time_step_params,
                        counter_flow=h_data["counter_flow"],
                        load_method=self.load_method,
                    )
                    coupled_pipes_dict[h_id] = this_horiz

            for h_id, partner in partners.items():
                coupled_pipes_dict[h_id].coupled_pipe = coupled_pipes_dict[partner]

        # Flatten into the master horizontal list
        horizontal_pipes = isolated_pipes + list(coupled_pipes_dict.values())

        horizontal_matrix_size = sum(pipe.matrix_rows for pipe in horizontal_pipes)

        self.m_flow_loop = np.zeros(self.num_timesteps)
        self.pump_power_loop = np.zeros(self.num_timesteps)

        self.component_by_id = {
            component.name: component
            for component in [*buildings, *ground_heat_exchangers, *heat_exchangers, *horizontal_pipes]
        }
        ordered_ids = station_ids + (horizontal_ids if self.use_horizontal else [])
        self.components = [self.component_by_id[name] for name in ordered_ids]
        self.network_branch_by_component = {
            branch.component_id: branch
            for branch in self.network_graph.branches.values()
            if branch.component_id is not None
        }
        pump_branches = {
            branch.id: branch for branch in self.network_graph.branches.values() if branch.pump_id is not None
        }
        self.network_pump_mass_flow_history = {
            branch_id: np.zeros(self.num_timesteps, dtype=float) for branch_id in pump_branches
        }
        self.network_pump_power_history = {
            branch_id: np.zeros(self.num_timesteps, dtype=float) for branch_id in pump_branches
        }
        self.distribution_pump_branch = next(
            (branch for branch in pump_branches.values() if branch.branch_type == BranchType.PUMP),
            None,
        )
        self.horizontal_by_id = {
            component.name: component
            for component in self.components
            if isinstance(component, (IsolatedHorizontalPipe, CoupledHorizontalPipe))
        }
        self.horizontal_pressure_losses = {
            horizontal_id: np.zeros(self.num_timesteps, dtype=float)
            for horizontal_id in self.network_branch_by_horizontal_id
        }

        self.matrix_size = (
            sum(ghx.matrix_rows for ghx in ground_heat_exchangers)
            + sum(building.matrix_rows for building in buildings)
            + SourceSinkHeatExchanger.MATRIX_ROWS * self.num_heat_exchangers
            + horizontal_matrix_size
        )
        # Assigning downstream device to each component
        for i in range(len(self.components)):
            self.components[i].downstream_device = self.components[(i + 1) % len(self.components)]

        # Assigning row_indices
        idx_comp = 0
        for this_comp in self.components:
            this_comp.row_index = idx_comp
            # Use dynamic instance attribute if present, otherwise default to class attribute
            rows_required = getattr(this_comp, "matrix_rows", getattr(this_comp.__class__, "MATRIX_ROWS", 1))
            idx_comp += rows_required
            this_comp.downstream_index = idx_comp

        # set the last component to loop back to the start
        self.components[-1].downstream_index = 0

        # Assigning inlet_index
        common_inlet_index_bldg = None
        common_inlet_index_ghx = None
        if self.loop_config == CentralLoopType.TWOPIPE:
            common_inlet_index_bldg = next(
                (comp.row_index for comp in self.components if comp.comp_type == SimCompType.BUILDING),
                None,
            )
            common_inlet_index_ghx = next(
                (comp.row_index for comp in self.components if comp.comp_type == SimCompType.GROUND_HEAT_EXCHANGER),
                None,
            )

        for comp in self.components:
            if comp.comp_type == SimCompType.BUILDING:
                comp.inlet_index = common_inlet_index_bldg
            elif comp.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                comp.inlet_index = common_inlet_index_ghx
            elif comp.comp_type in (SimCompType.ISOLATED_HORIZONTAL_PIPE, SimCompType.COUPLED_HORIZONTAL_PIPE):
                # The upstream component writes directly to the horizontal pipe's inlet state.
                comp.inlet_index = comp.row_index
            else:
                pass

        self._initialize_network_thermal_state()

    def _initialize_network_thermal_state(self) -> None:
        """Allocate thermal unknowns for the compiled network."""
        index = 0
        self.network_node_temp_index: dict[str, int] = {}
        for node_id in self.network_graph.nodes:
            self.network_node_temp_index[node_id] = index
            index += 1

        self.network_branch_outlet_index: dict[str, int] = {}
        self.network_ghe_indices: dict[str, tuple[int, int, int]] = {}
        self.network_horizontal_indices: dict[str, list[tuple[int, int, int]]] = {}
        for branch in self.network_graph.branches.values():
            if self.use_horizontal and branch.thermal_model_id is not None:
                horizontal = self.horizontal_by_id[branch.thermal_model_id]
                segment_indices: list[tuple[int, int, int]] = []
                for _ in range(horizontal.num_segments):
                    mean_index = index
                    heat_transfer_index = index + 1
                    outlet_index = index + 2
                    index += 3
                    segment_indices.append((mean_index, heat_transfer_index, outlet_index))
                self.network_horizontal_indices[branch.id] = segment_indices
                self.network_branch_outlet_index[branch.id] = segment_indices[-1][2]
            else:
                self.network_branch_outlet_index[branch.id] = index
                index += 1

            if branch.branch_type == BranchType.GROUND_HEAT_EXCHANGER:
                borefield_inlet_index = index
                mean_index = index + 1
                heat_transfer_index = index + 2
                index += 3
                self.network_ghe_indices[branch.id] = (
                    borefield_inlet_index,
                    mean_index,
                    heat_transfer_index,
                )

        self.network_matrix_size = index
        initial_temperature = float(np.mean([ghe.ghe_manager.soil.ugt for ghe in self.ground_heat_exchangers]))
        self.network_node_temperatures = {
            node_id: np.full(self.num_timesteps, initial_temperature, dtype=float)
            for node_id in self.network_graph.nodes
        }
        self.network_branch_outlet_temperatures = {
            branch_id: np.full(self.num_timesteps, initial_temperature, dtype=float)
            for branch_id in self.network_graph.branches
        }

    def size_and_simulate(self):
        if np.any([ghe.ghe_manager.is_sizable for ghe in self.ground_heat_exchangers]):
            if self.search_method in ("global_bupcrs", "global_bupcrs_br"):
                self.design_system_single_bupcrs()
            elif self.search_method == "global_rowwise":
                self.design_system_single_rowwise()
            elif self.search_method == "nelder_mead":
                self.design_system_optimizer()
            else:
                raise ValueError("search_method does not match any implemented.")
            self.size_ground_heat_exchangers()
        else:
            for ghe in self.ground_heat_exchangers:
                ghe.update_ghe_parameters()
            self.solve_system()
        print("Number of simulations completed: ", self.number_of_simulations)

    def calculate_building_excess(self) -> float:
        excesses = (building.get_excess_temperature() for building in self.buildings)
        return max((excess for excess in excesses if excess is not None), default=0.0)

    def append_new_coordinates(self, iteration_name: str) -> None:
        # Each entry records the layouts at this iteration, so it must not follow later changes.
        coordinates = {ghe.name: deepcopy(ghe.borefield_coordinates) for ghe in self.ground_heat_exchangers}
        # The network reserves the "__" prefix for IDs, so this fallback cannot collide with a field.
        label = "__iteration_name" if "name" in coordinates else "name"
        self.coordinate_locations[len(self.coordinate_locations)] = {label: iteration_name, **coordinates}

    def set_ground_heat_exchanger_size(self, ratio):
        for ghe in self.sizable_ground_heat_exchangers:
            if not ghe.is_bypassed:
                height = max(ghe.ghe_manager.min_height, ratio * ghe.ghe_manager.max_height)
                ghe.update_ghe_design_height(height)
                ghe.update_ghe_parameters()

    def fields_stopping_when_design_unmet(self) -> list[str]:
        """Name the sizable fields whose design.continue_if_design_unmet is false."""
        return [str(ghe.name) for ghe in self.sizable_ground_heat_exchangers if ghe.continue_if_design_unmet is False]

    def size_ground_heat_exchangers(self, size_tolerance=1e-3):
        if len(self.sizable_ground_heat_exchangers) < 1:
            raise ValueError("In order to size ground heatexhangers, at least one must be sizable.")
        r_min = 0.0
        r_max = 1.0

        max_excess_temperature = self.calculate_building_excess()
        if max_excess_temperature > 0:
            stopping_fields = self.fields_stopping_when_design_unmet() if self.apply_continue_if_design_unmet else []
            if stopping_fields:
                raise DesignUnmetError(
                    f"District design exceeds a building temperature limit by {max_excess_temperature:.3g} °C "
                    "at maximum borehole height. "
                    + design_unmet_fields_message(stopping_fields, "the maximum-height design")
                )
            warnings.warn(
                f"District design exceeds a building temperature limit by {max_excess_temperature:.3g} °C "
                "at maximum borehole height. Reporting the maximum-height design.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.set_ground_heat_exchanger_size(r_max)
            self.solve_system(detailed=True)
            self._record_height_iteration(self.calculate_building_excess())
            return
        while True:
            r_mid = 0.5 * (r_min + r_max)
            self.set_ground_heat_exchanger_size(r_mid)
            self.solve_system(detailed=False)
            mid_et = self.calculate_building_excess()
            self._record_height_iteration(mid_et)
            if mid_et > 0:
                r_min = r_mid
            else:
                r_max = r_mid
            if abs(r_max - r_min) < size_tolerance:
                break
        self.set_ground_heat_exchanger_size(r_max)
        self.solve_system(detailed=True)
        # The search summary ends with the selected design, which the last bisection step may have rejected.
        self._record_height_iteration(self.calculate_building_excess())
        return

    def _record_height_iteration(self, excess_temperature: float) -> None:
        """Add a borehole-height sizing iteration of the current layout to the search summary."""
        self.nbh_selections.append(self.nbh_selections[-1])
        self.excess_temperatures.append(excess_temperature)
        nbh_val, td_val, height_val = self.get_nbh_and_td()
        self.nbh_values.append(nbh_val)
        self.total_drilling_values.append(td_val)
        self.borehole_heights.append(height_val)
        self.objective_function_values.append(0.0)
        if self.search_method == "nelder_mead":
            self.angles.append(self.angles[-1])
            self.nbh_vectors.append(self.nbh_vectors[-1])

    def initialize_system_ghes(self, need_penalty=False):
        # Get penalty multiplier based on the estimated number of maximum boreholes and maximum borehole height.
        if need_penalty:
            self.penalty_baseline = 0
            for i, ghe in enumerate(self.ground_heat_exchangers):
                self.penalty_baseline += (
                    ghe.ghe_manager.get_design_area() * BOREHOLES_PER_SQUARE_METER * ghe.ghe_manager.max_height
                )
        for ghe in self.ground_heat_exchangers:
            if ghe.ghe_manager.is_sizable:
                ghe.update_ghe_design_coordinate([[0.0, 0.0]])
            ghe.update_ghe_parameters()
        self.guess_idx = -1

    def design_system_single_bupcrs(self):
        # Perform initial sizing of GHEs
        self.initialize_system_ghes(need_penalty=False)

        property_boundaries = []
        nogo_zones = []
        b_min = None
        for ghe in self.sizable_ground_heat_exchangers:
            if ghe.ghe_manager.geom_type == DesignGeomType.BIRECTANGLECONSTRAINED:
                property_boundaries.append(ghe.ghe_manager.geometric_constraint.property_boundary)
                ng = ghe.ghe_manager.geometric_constraint.no_go_boundaries
                if ng is not None:
                    nogo_zones.extend(ng)
                # One grid spans every field, so its spacing must meet the largest of their minimum spacings.
                if b_min is None:
                    b_min = ghe.ghe_manager.geometric_constraint.b_min
                else:
                    b_min = max(b_min, ghe.ghe_manager.geometric_constraint.b_min)
            else:
                raise ValueError(
                    'All GHEs must be of type "BIRECTANGLECONSTRAINED" for use in the global BUPCRS'
                    "system design algorithm."
                )

        self.domain, self.field_descriptors = polygonal_land_constraint_multi_field(
            b_min, property_boundaries, no_go_boundaries=nogo_zones
        )
        # Keep only the layouts in which every field is within its maximum_borehole_count.
        caps = [ghe.ghe_manager.max_boreholes for ghe in self.sizable_ground_heat_exchangers]
        if any(cap is not None for cap in caps):
            kept = [
                index
                for index, fields in enumerate(self.domain)
                if all(cap is None or len(coordinates) <= cap for coordinates, cap in zip(fields, caps, strict=True))
            ]
            if not kept:
                raise ValueError(
                    "No global BUPCRS layout keeps every field within its maximum_borehole_count. Raise the counts, "
                    "or increase the minimum borehole spacing."
                )
            self.domain = [self.domain[index] for index in kept]
            self.field_descriptors = [self.field_descriptors[index] for index in kept]

        def objective(field_index, ignore_previous=False, detailed=False):
            self.guess_idx += 1
            eval_key = self.field_descriptors[field_index]
            self.nbh_selections.append(eval_key)
            if eval_key in self.previous_objective_function_evaluations and not ignore_previous:
                self.nbh_values.append(self.previous_objective_function_evaluations[eval_key]["NBH"])
                self.total_drilling_values.append(self.previous_objective_function_evaluations[eval_key]["TD"])
                self.excess_temperatures.append(self.previous_objective_function_evaluations[eval_key]["EXC"])
                self.objective_function_values.append(self.previous_objective_function_evaluations[eval_key]["EXC"])
                self.borehole_heights.append(
                    self.previous_objective_function_evaluations[eval_key]["TD"]
                    / self.previous_objective_function_evaluations[eval_key]["NBH"]
                )
                return self.previous_objective_function_evaluations[eval_key]["EXC"]
            coords = self.domain[field_index]
            for i, coord in enumerate(coords):
                ghe = self.sizable_ground_heat_exchangers[i]
                ghe.update_ghe_design_coordinate(coord)
            nbh_val = 0
            total_drilling_val = 0.0
            for ghe in self.ground_heat_exchangers:
                ghe.update_ghe_parameters()
                nbh_val += ghe.nbh
                total_drilling_val += ghe.nbh * ghe.ghe_manager.current_ghe.bhe.borehole.H
            self.solve_system(detailed=detailed)
            self.nbh_values.append(nbh_val)
            self.total_drilling_values.append(total_drilling_val)
            self.borehole_heights.append(total_drilling_val / nbh_val)
            self.append_new_coordinates(f"{self.guess_idx}")
            excess_temp = self.calculate_building_excess()
            self.excess_temperatures.append(excess_temp)
            self.objective_function_values.append(excess_temp)
            self.previous_objective_function_evaluations[eval_key] = {
                "NBH": nbh_val,
                "TD": total_drilling_val,
                "EXC": excess_temp,
                "OFE": excess_temp,
            }
            return excess_temp

        def final_bupcrs_adjustment(nbhs, detailed=False):
            self.guess_idx += 1
            self.nbh_selections.append("Final Placement Adjustment")
            for i, ghe in enumerate(self.sizable_ground_heat_exchangers):
                ghe.update_ghe_design_desired_nbh(len(nbhs[i]))
            nbh_val = 0
            total_drilling_val = 0.0
            for ghe in self.ground_heat_exchangers:
                ghe.update_ghe_parameters()
                nbh_val += ghe.nbh
                total_drilling_val += ghe.nbh * ghe.ghe_manager.current_ghe.bhe.borehole.H
            self.solve_system(detailed=detailed)
            self.nbh_values.append(nbh_val)
            self.total_drilling_values.append(total_drilling_val)
            self.borehole_heights.append(total_drilling_val / nbh_val)
            self.append_new_coordinates(f"{self.guess_idx}")
            excess_temp = self.calculate_building_excess()
            self.excess_temperatures.append(excess_temp)
            self.objective_function_values.append(excess_temp)

        if self.exhaustive_search:
            x_range = np.arange(0, len(self.domain))
            total = x_range.shape[0]
            sample_rate = self.sample_rate
            candidates = []
            for i, index in enumerate(x_range):
                if index % sample_rate == 0:
                    print(f"Percent Completed: {100 * index / total}")
                candidates.append((i, objective(i), self.total_drilling_values[-1]))
            # Rebuild the selected layout, which need not be the last one evaluated.
            selected_idx = self._select_exhaustive_candidate(candidates)
            _ = objective(selected_idx, ignore_previous=True)
            if self.remove_boreholes:
                final_bupcrs_adjustment(self.domain[selected_idx])
        else:
            min_idx = 0
            max_idx = len(self.domain) - 1
            min_result = objective(min_idx)
            max_result = objective(max_idx)
            if min_result <= 0 and max_result <= 0:
                _ = objective(min_idx, ignore_previous=True)
                if self.remove_boreholes:
                    final_bupcrs_adjustment(self.domain[min_idx])
            elif min_result > 0 and max_result > 0:
                # raise ValueError("Largest borefield cannot meet system temperature requirements. It is suggested"
                #                  "that the minimum spacing or available property area is adjusted to allow for "
                #                  "additional boreholes.")
                _ = objective(max_idx, ignore_previous=True)
                if self.remove_boreholes:
                    final_bupcrs_adjustment(self.domain[max_idx])
            elif min_result >= 0 >= max_result:
                while True:
                    m_idx = int(0.5 * (min_idx + max_idx))
                    if m_idx in (min_idx, max_idx):
                        break
                    m_result = objective(m_idx)
                    if m_result > 0:
                        min_idx = m_idx
                    elif m_result <= 0:
                        max_idx = m_idx
                    else:
                        raise ValueError(
                            "The has been an error in the bisection search logic of the "
                            '"design_system_single_bupcrs" algorithm. Please report.'
                        )
                _ = objective(max_idx, ignore_previous=True)
                if self.remove_boreholes:
                    final_bupcrs_adjustment(self.domain[max_idx])
            else:
                raise ValueError(
                    "There has been an error in the bracketing logic of the"
                    ' "design_system_single_bupcrs" algorithm. Please report.'
                )

    @staticmethod
    def _select_exhaustive_candidate(candidates: list[tuple[Any, float, float]]) -> Any:
        """Return the key of the layout that meets the limits with the least drilling, or else has the least excess.

        Each candidate is a layout's key, its excess temperature, and its total drilling at maximum borehole height.
        """
        feasible = [candidate for candidate in candidates if candidate[1] <= 0]
        if feasible:
            return min(feasible, key=lambda candidate: candidate[2])[0]
        return min(candidates, key=lambda candidate: candidate[1])[0]

    @staticmethod
    def _get_rowwise_spacing_bounds(ground_heat_exchangers):
        if not ground_heat_exchangers:
            raise ValueError("At least one sizable GHE is required for the global ROWWISE system design algorithm.")

        constraints = []
        for ghe in ground_heat_exchangers:
            if ghe.ghe_manager.geom_type == DesignGeomType.ROWWISE:
                constraints.append(ghe.ghe_manager.geometric_constraint)
            else:
                raise ValueError(
                    'All GHEs must be of type "ROWWISE" for use in the global ROWWISEsystem design algorithm.'
                )

        min_target_spacing = max(constraint.min_spacing for constraint in constraints)
        max_target_spacing = min(constraint.max_spacing for constraint in constraints)
        if min_target_spacing > max_target_spacing:
            raise ValueError("Row-wise GHE target-spacing constraints do not have a common range.")

        return min_target_spacing, max_target_spacing

    def design_system_single_rowwise(self):
        min_target_spacing, max_target_spacing = self._get_rowwise_spacing_bounds(self.sizable_ground_heat_exchangers)

        # Perform initial sizing of GHEs
        self.initialize_system_ghes(need_penalty=False)

        def objective(target_spacing, detailed=False):
            self.guess_idx += 1
            eval_key = f"{target_spacing:.3f}m"
            print(eval_key)
            self.nbh_selections.append(eval_key)
            for ghe in self.sizable_ground_heat_exchangers:
                ghe.update_ghe_design_target_spacing(target_spacing)
            nbh_val = 0
            total_drilling_val = 0.0
            for ghe in self.ground_heat_exchangers:
                ghe.update_ghe_parameters()
                nbh_val += ghe.nbh
                total_drilling_val += ghe.nbh * ghe.ghe_manager.current_ghe.bhe.borehole.H
            self.solve_system(detailed=detailed)
            self.nbh_values.append(nbh_val)
            self.total_drilling_values.append(total_drilling_val)
            self.borehole_heights.append(total_drilling_val / nbh_val)
            self.append_new_coordinates(f"{self.guess_idx}")
            excess_temp = self.calculate_building_excess()
            self.excess_temperatures.append(excess_temp)
            self.objective_function_values.append(excess_temp)
            return excess_temp

        if self.exhaustive_search:
            x_range = np.linspace(min_target_spacing, max_target_spacing, num=19)
            total = x_range.shape[0]
            sample_rate = self.sample_rate
            candidates = []
            for i, spacing in enumerate(x_range):
                if i % sample_rate == 0:
                    print(f"Percent Completed: {100 * i / total}")
                candidates.append((spacing, objective(spacing), self.total_drilling_values[-1]))
            # Rebuild the selected layout, which need not be the last one evaluated.
            _ = objective(self._select_exhaustive_candidate(candidates))
        else:
            min_result = objective(max_target_spacing)
            max_result = objective(min_target_spacing)
            if min_result <= 0 and max_result <= 0:
                _ = objective(max_target_spacing)
            elif min_result > 0 and max_result > 0:
                # raise ValueError("Largest borefield cannot meet system temperature requirements. It is suggested"
                #                  "that the minimum spacing or available property area is adjusted to allow for "
                #                  "additional boreholes.")
                _ = objective(min_target_spacing)
            elif min_result >= 0 >= max_result:
                n_iter = 0
                while n_iter < self.max_iter:
                    n_iter += 1
                    if isclose(max_target_spacing, min_target_spacing, abs_tol=0.001):
                        break
                    mid_spacing = 0.5 * (min_target_spacing + max_target_spacing)
                    mid_result = objective(mid_spacing)
                    if mid_result > 0:
                        max_target_spacing = mid_spacing
                    elif mid_result <= 0:
                        min_target_spacing = mid_spacing
                    else:
                        raise ValueError(
                            "The has been an error in the bisection search logic of the "
                            '"design_system_single_rowwise" algorithm. Please report.'
                        )
                _ = objective(min_target_spacing)
            else:
                raise ValueError(
                    "There has been an error in the bracketing logic of the"
                    ' "design_system_single_bupcrs" algorithm. Please report.'
                )

    def design_system_optimizer(
        self,
    ):
        # max_iter = self.max_iter
        number_of_restarts = self.number_of_restarts
        excess_temperature_tolerance = self.excess_temperature_tolerance

        self.initialize_system_ghes(need_penalty=True)

        self.nbh_bounds = []
        for ghe in self.sizable_ground_heat_exchangers:
            self.nbh_bounds.append(ghe.ghe_manager.design.get_bounds())
        number_of_sizable_ghes = len(self.sizable_ground_heat_exchangers)

        def nbh_sim(nbhs):
            if np.all(nbhs == 0):
                raise ValueError('Only empty borefields given to "nbh_sim".')
            nbhs = [round(nbh) for nbh in nbhs]
            eval_key = "_".join([str(nbh) for nbh in nbhs])
            if eval_key in self.previous_objective_function_evaluations:
                for i, ghe in enumerate(self.ground_heat_exchangers):
                    ghe.ghe_manager.current_ghe.nbh = self.previous_objective_function_evaluations[eval_key]["NBHS"][i]
                    ghe.borefield_coordinates = self.previous_objective_function_evaluations[eval_key]["coords"][i]
                return self.previous_objective_function_evaluations[eval_key]["EXC"], eval_key
            for i, nbh in enumerate(nbhs):
                ghe = self.sizable_ground_heat_exchangers[i]
                ghe.update_ghe_design_desired_nbh(nbh)
                ghe.update_ghe_parameters()
            self.solve_system()
            excess_temp = self.calculate_building_excess()
            self.previous_objective_function_evaluations[eval_key] = {
                "EXC": excess_temp,
                "NBHS": [ghe.ghe_manager.current_ghe.nbh for ghe in self.ground_heat_exchangers],
                "coords": [ghe.borefield_coordinates for ghe in self.ground_heat_exchangers],
            }
            return excess_temp, eval_key

        self.inner_obj_func = nbh_sim

        def objective(spherical_angles):
            self.guess_idx += 1
            # Find the nbh ratio unit vector from the spherical angles
            number_of_angles = len(spherical_angles)
            self.angles.append("_".join([str(angle) for angle in spherical_angles]))
            ratios = np.zeros(number_of_angles + 1, dtype=float)
            sin_multiplier = 1.0
            for sdx in range(number_of_angles + 1):
                if sdx == number_of_angles:
                    ratios[sdx] = sin_multiplier
                else:
                    current_angle = spherical_angles[sdx]
                    ratios[sdx] = sin_multiplier * cos(current_angle)
                    sin_multiplier *= sin(current_angle)
            # To make the search progression easier to understand, we will be keeping track of the nbh ratios
            # of the borefields rather than the angles. We would also like the ratios to sum up to 1.
            r_one = 1.0 / np.sum(ratios)
            self.nbh_vectors.append("_".join([str(rat * r_one) for rat in ratios]))
            # Next the minimum and maximum length of the nbh-vectors must be determined before rootfinding.
            # The minimum length is when any borefield has a non-zero number of boreholes.
            # The maximum length is when the vector intersects the Maximum NBH bounds.
            r_min = np.inf
            r_max = np.inf
            for r_idx, ratio in enumerate(ratios):
                if ratio == 0:
                    r_r_min = np.inf
                    r_r_max = np.inf
                else:
                    # We will be rounding the nbh vector to the nearest integer, so a value of 0.5 would round up to
                    # an NBH of 1.
                    r_r_min = (0.5 + 1e-8) / ratio
                    r_r_max = self.nbh_bounds[r_idx][1] / ratio
                r_min = min(r_min, r_r_min)
                r_max = min(r_max, r_r_max)

            # Next, we need to check if this angle actually brackets a root.
            min_eft, min_eval_key = self.inner_obj_func(ratios * r_min)
            _, min_td, _ = self.get_nbh_and_td()
            max_eft, max_eval_key = self.inner_obj_func(ratios * r_max)
            max_nbh, max_td, max_height = self.get_nbh_and_td()

            if min_eft > 0 and max_eft > 0:
                self.excess_temperatures.append(max_eft)
                nbh_val, total_drilling_val = max_nbh, max_td
                self.nbh_values.append(nbh_val)
                self.total_drilling_values.append(total_drilling_val)
                self.append_new_coordinates(f"{self.guess_idx}")
                total_drilling_val += self.penalty_baseline * (max_eft + 1.0) ** 2
                self.objective_function_values.append(total_drilling_val)
                self.nbh_selections.append(max_eval_key)
                self.borehole_heights.append(max_height)
                return total_drilling_val
            elif min_eft <= 0 and max_eft <= 0:
                _, _ = self.inner_obj_func(ratios * r_min)
                self.excess_temperatures.append(min_eft)
                nbh_val, total_drilling_val, height_val = self.get_nbh_and_td()
                self.nbh_values.append(nbh_val)
                self.total_drilling_values.append(total_drilling_val)
                self.append_new_coordinates(f"{self.guess_idx}")
                self.objective_function_values.append(total_drilling_val)
                self.nbh_selections.append(min_eval_key)
                self.borehole_heights.append(height_val)
                return total_drilling_val
            elif min_eft >= 0 >= max_eft:
                while True:
                    r_mid = 0.5 * (r_min + r_max)
                    mid_eft, mid_eval_key = self.inner_obj_func(ratios * r_mid)
                    _, mid_td, _ = self.get_nbh_and_td()
                    if mid_eval_key in (min_eval_key, max_eval_key):
                        break
                    if mid_eft > 0:
                        min_eft = mid_eft
                        min_td = mid_td
                        r_min = r_mid
                        min_eval_key = mid_eval_key
                    else:
                        max_eft = mid_eft
                        max_td = mid_td
                        r_max = r_mid
                        max_eval_key = mid_eval_key
                if min_eft <= -max_eft:
                    min_nbhs = np.array([round(nbh) for nbh in (ratios * r_min)], dtype=float)
                    r_max = min((min_nbhs + 1) / (ratios + 1e-16))
                    max_eft, max_eval_key = self.inner_obj_func(ratios * r_max)
                    max_nbh, max_td, max_height = self.get_nbh_and_td()
                else:
                    max_nbhs = np.array([round(nbh) for nbh in (ratios * r_max)], dtype=float)
                    r_min = max((max_nbhs - 1) / (ratios + 1e-16))
                    min_eft, min_eval_key = self.inner_obj_func(ratios * r_min)
                    _, min_td, _ = self.get_nbh_and_td()
                excess_temp, final_eval_key = self.inner_obj_func(ratios * r_max)
                nbh_val, total_drilling_value, height_val = self.get_nbh_and_td()
                self.nbh_values.append(nbh_val)
                self.total_drilling_values.append(total_drilling_value)
                self.append_new_coordinates(f"{self.guess_idx}")
                self.excess_temperatures.append(excess_temp)
                self.nbh_selections.append(final_eval_key)
                self.borehole_heights.append(height_val)
                if max_td != min_td:
                    interp_r = -min_eft * (r_max - r_min) / (max_eft - min_eft) + r_min
                    obf_val = (max_td - min_td) / (r_max - r_min) * (interp_r - r_min) + min_td
                else:
                    obf_val = total_drilling_value
                self.objective_function_values.append(obf_val)
                return obf_val
            else:
                raise ValueError("Bisection search in NBH ray-cast is producing unexpected results.")

        number_of_search_dimensions = number_of_sizable_ghes - 1
        if number_of_search_dimensions == 0:
            # With one sizable field, the borehole-count ray has no direction to optimize.
            objective([])
        elif self.exhaustive_search:
            x_range = np.linspace(0, PI_OVER_2, num=19)
            total = x_range.shape[0] ** number_of_search_dimensions
            sample_rate = self.sample_rate
            best_angles, best_value = None, np.inf
            for index, angles in enumerate(product(x_range, repeat=number_of_search_dimensions)):
                if index % sample_rate == 0:
                    print(f"Percent Completed: {100 * index / total}")
                value = objective(angles)
                if value < best_value:
                    best_angles, best_value = angles, value
            # Rebuild the best design, which need not be the last one evaluated.
            objective(best_angles)
        else:
            initial_guess = [0.5 * PI_OVER_2 for _ in range(number_of_search_dimensions)]
            initial_simplex = [initial_guess]
            bounds = []
            for i in range(number_of_search_dimensions):
                local_guess = [PI_OVER_2 for _ in range(number_of_search_dimensions)]
                local_guess[i] = 0.0
                initial_simplex.append(local_guess)
                bounds.append((0.0, PI_OVER_2))
            for i in range(number_of_restarts + 1):
                if i == 0:
                    result = minimize(
                        objective,
                        initial_guess,
                        method="Nelder-Mead",
                        bounds=bounds,
                        options={"initial_simplex": initial_simplex, "fatol": excess_temperature_tolerance},
                    )
                else:
                    result = minimize(
                        objective,
                        initial_guess,
                        method="Nelder-Mead",
                        bounds=bounds,
                        options={"fatol": excess_temperature_tolerance},
                    )
                initial_guess = result.x
                print(f"Finished Nelder-Mead Round: {i}; Solver Successful?: {result.success}")

            _ = objective(initial_guess)

        # A cached evaluation restores the reported coordinates. Rebuild the selected fields
        # so height sizing starts with their geometry and simulated building EFTs.
        for ghe in self.sizable_ground_heat_exchangers:
            ghe.update_ghe_design_coordinate(ghe.borefield_coordinates)
            ghe.update_ghe_parameters()
        self.solve_system(detailed=False)

    def get_nbh_and_td(self):
        nbh_val = 0
        total_drilling_val = 0.0
        for ghe in self.ground_heat_exchangers:
            nbh_val += ghe.ghe_manager.current_ghe.nbh
            total_drilling_val += ghe.ghe_manager.current_ghe.nbh * ghe.ghe_manager.current_ghe.bhe.borehole.H
        return nbh_val, total_drilling_val, total_drilling_val / nbh_val

    def solve_system(self, detailed=True):
        self.number_of_simulations += 1
        self.solve_system_standard(detailed=detailed)

    def _network_previous_node_temperature(self, node_id: str, idx_timestep: int) -> float:
        if idx_timestep <= 1:
            return float(self.network_node_temperatures[node_id][0])
        return float(self.network_node_temperatures[node_id][idx_timestep - 2])

    def _network_branch_upstream_node(self, branch) -> str:
        return branch.node_b if branch.mass_flow < 0.0 else branch.node_a

    def _append_network_node_equations(
        self, matrix_rows: list[np.ndarray], matrix_rhs: list[float], idx_timestep: int
    ) -> None:
        for node_id in self.network_graph.nodes:
            row = np.zeros(self.network_matrix_size, dtype=float)
            incoming = self.network_graph.incoming_branches(node_id)
            if incoming:
                total_flow = sum(abs(branch.mass_flow) for branch in incoming)
                row[self.network_node_temp_index[node_id]] = -total_flow
                for branch in incoming:
                    row[self.network_branch_outlet_index[branch.id]] += abs(branch.mass_flow)
                rhs = 0.0
            else:
                row[self.network_node_temp_index[node_id]] = 1.0
                rhs = self._network_previous_node_temperature(node_id, idx_timestep)
            matrix_rows.append(row)
            matrix_rhs.append(rhs)

    def _append_network_building_equation(
        self,
        branch,
        building: Building,
        upstream_index: int,
        outlet_index: int,
        idx_timestep: int,
        matrix_rows: list[np.ndarray],
        matrix_rhs: list[float],
    ) -> None:
        row = np.zeros(self.network_matrix_size, dtype=float)
        mass_flow = abs(branch.mass_flow)
        if mass_flow <= FLOW_TOLERANCE:
            row[upstream_index] = 1.0
            row[outlet_index] = -1.0
            rhs = 0.0
        elif building.constant_cop:
            if building.loads is None:
                raise ValueError(f"Constant-COP loads were not initialized for building '{building.ID}'.")
            row[upstream_index] = mass_flow * self.fluid.cp
            row[outlet_index] = -mass_flow * self.fluid.cp
            rhs = building.loads[idx_timestep - 1]
        else:
            previous_inlet = building.t_in[0 if idx_timestep == 1 else idx_timestep - 2]
            r1, r2 = building.calc_r1_r2(previous_inlet, idx_timestep - 1)
            row[upstream_index] = mass_flow * self.fluid.cp + r1
            row[outlet_index] = -mass_flow * self.fluid.cp
            rhs = -r2
        matrix_rows.append(row)
        matrix_rhs.append(rhs)

    def _append_network_ghe_equations(
        self,
        branch,
        ghe: GHX,
        upstream_index: int,
        outlet_index: int,
        idx_timestep: int,
        matrix_rows: list[np.ndarray],
        matrix_rhs: list[float],
    ) -> None:
        borefield_inlet_index, mean_index, heat_transfer_index = self.network_ghe_indices[branch.id]
        network_flow = branch.mass_flow
        thermal_flow = abs(ghe.update_effective_mass_flow(network_flow, idx_timestep - 1))
        network_flow_abs = abs(network_flow)
        recirculation_flow = max(0.0, thermal_flow - network_flow_abs)

        # Advance the previous interval's load even when circulation stops in the current interval.
        history_term = ghe.calc_history_term(idx_timestep) if not ghe.is_bypassed else 0.0
        if thermal_flow <= FLOW_TOLERANCE:
            equations = [
                ({upstream_index: 1.0, outlet_index: -1.0}, 0.0),
                ({borefield_inlet_index: 1.0, outlet_index: -1.0}, 0.0),
                ({mean_index: 2.0, borefield_inlet_index: -1.0, outlet_index: -1.0}, 0.0),
                ({heat_transfer_index: 1.0}, 0.0),
            ]
        else:
            if ghe.c_n is None or ghe.height is None:
                raise ValueError(f"GHE '{ghe.ID}' thermal parameters were not initialized.")
            equations = [
                (
                    {
                        borefield_inlet_index: thermal_flow,
                        upstream_index: -network_flow_abs,
                        outlet_index: -recirculation_flow,
                    },
                    0.0,
                ),
                ({mean_index: 2.0, borefield_inlet_index: -1.0, outlet_index: -1.0}, 0.0),
                ({mean_index: 1.0, heat_transfer_index: ghe.c_n[idx_timestep - 1]}, history_term),
                (
                    {
                        borefield_inlet_index: thermal_flow * ghe.cp,
                        outlet_index: -thermal_flow * ghe.cp,
                        heat_transfer_index: ghe.height * ghe.nbh,
                    },
                    0.0,
                ),
            ]

        for coefficients, rhs in equations:
            row = np.zeros(self.network_matrix_size, dtype=float)
            for column, coefficient in coefficients.items():
                row[column] = coefficient
            matrix_rows.append(row)
            matrix_rhs.append(rhs)

    def _append_network_source_sink_heat_exchanger_equation(
        self,
        branch,
        heat_exchanger: SourceSinkHeatExchanger,
        upstream_index: int,
        outlet_index: int,
        idx_timestep: int,
        matrix_rows: list[np.ndarray],
        matrix_rhs: list[float],
    ) -> None:
        previous_inlet = heat_exchanger.t_in[0 if idx_timestep == 1 else idx_timestep - 2]
        heat_exchanger.control_t_in[idx_timestep - 1] = previous_inlet
        is_running = heat_exchanger.is_running(previous_inlet)
        heat_exchanger.operating[idx_timestep - 1] = is_running

        loop_capacity_rate = abs(branch.mass_flow) * self.fluid.cp
        source_capacity_rate = heat_exchanger.source_flow_rate * self.fluid.cp if is_running else 0.0
        minimum_capacity_rate = min(source_capacity_rate, loop_capacity_rate)
        effective_capacity_rate = heat_exchanger.effectiveness * minimum_capacity_rate

        row = np.zeros(self.network_matrix_size, dtype=float)
        if loop_capacity_rate <= FLOW_TOLERANCE:
            row[upstream_index] = 1.0
            row[outlet_index] = -1.0
            rhs = 0.0
        else:
            # (C_loop - effectiveness * C_min) * T_in - C_loop * T_out
            #     = -(effectiveness * C_min) * T_source
            row[upstream_index] = loop_capacity_rate - effective_capacity_rate
            row[outlet_index] = -loop_capacity_rate
            rhs = -effective_capacity_rate * heat_exchanger.source_temp

        matrix_rows.append(row)
        matrix_rhs.append(rhs)

    def _append_network_horizontal_equations(
        self,
        branch,
        horizontal: IsolatedHorizontalPipe | CoupledHorizontalPipe,
        upstream_index: int,
        idx_timestep: int,
        matrix_rows: list[np.ndarray],
        matrix_rhs: list[float],
    ) -> None:
        horizontal.compute_history_terms(idx_timestep)
        segment_indices = self.network_horizontal_indices[branch.id]
        mass_cp = abs(branch.mass_flow) * horizontal.cp
        dt_sec = (horizontal.time_array[idx_timestep] - horizontal.time_array[idx_timestep - 1]) * SEC_IN_HR
        cap_coeff = horizontal.C_f_seg / dt_sec
        current_time_sec = horizontal.time_array[idx_timestep] * SEC_IN_HR
        previous_time_sec = horizontal.time_array[idx_timestep - 1] * SEC_IN_HR
        current_ugt = horizontal.calculate_current_ugt(current_time_sec)
        previous_ugt = horizontal.calculate_current_ugt(previous_time_sec)
        for segment_number, (mean_index, heat_transfer_index, outlet_index) in enumerate(segment_indices):
            inlet_index = upstream_index if segment_number == 0 else segment_indices[segment_number - 1][2]
            previous_mean = horizontal.t_mean_seg[segment_number, idx_timestep - 1]

            response_row = np.zeros(self.network_matrix_size, dtype=float)
            response_row[heat_transfer_index] = 1.0
            response_row[mean_index] = -horizontal.y_n[idx_timestep]
            response_rhs = horizontal.history_term_seg[segment_number, idx_timestep] + horizontal.y_n[idx_timestep] * (
                -current_ugt - previous_mean + previous_ugt
            )
            if isinstance(horizontal, CoupledHorizontalPipe):
                if horizontal.coupled_pipe is None:
                    raise ValueError(f"Coupled horizontal pipe '{horizontal.name}' has no partner.")
                partner_name = horizontal.coupled_pipe.name
                if partner_name is None:
                    raise ValueError(f"Coupled horizontal pipe '{horizontal.name}' has an unnamed partner.")
                partner_branch = self.network_branch_by_horizontal_id[partner_name]
                partner_indices = self.network_horizontal_indices[partner_branch.id]
                partner_segment = (
                    horizontal.num_segments - 1 - segment_number if horizontal.counter_flow else segment_number
                )
                partner_mean_index = partner_indices[partner_segment][0]
                partner_previous_mean = horizontal.coupled_pipe.t_mean_seg[partner_segment, idx_timestep - 1]
                response_row[partner_mean_index] = -horizontal.y_cross[idx_timestep]
                response_rhs += horizontal.y_cross[idx_timestep] * (-current_ugt - partner_previous_mean + previous_ugt)

            mean_row = np.zeros(self.network_matrix_size, dtype=float)
            if abs(branch.mass_flow) <= FLOW_TOLERANCE:
                # Stagnant fluid still exchanges heat with the soil and stores it locally.
                mean_row[mean_index] = 1.0
            else:
                mean_row[inlet_index] = -1.0
                mean_row[mean_index] = 2.0
            mean_row[outlet_index] = -1.0

            energy_row = np.zeros(self.network_matrix_size, dtype=float)
            energy_row[inlet_index] = mass_cp
            energy_row[outlet_index] = -mass_cp
            energy_row[heat_transfer_index] = -horizontal.L_seg
            energy_row[mean_index] = -cap_coeff
            energy_rhs = -cap_coeff * previous_mean

            matrix_rows.extend((response_row, mean_row, energy_row))
            matrix_rhs.extend((response_rhs, 0.0, energy_rhs))

    def _solve_network_thermal(self, idx_timestep: int, detailed: bool) -> None:
        matrix_rows: list[np.ndarray] = []
        matrix_rhs: list[float] = []
        map_rows: list[tuple[int, Building, int, int]] = []
        self._append_network_node_equations(matrix_rows, matrix_rhs, idx_timestep)

        for branch in self.network_graph.branches.values():
            upstream_node = self._network_branch_upstream_node(branch)
            upstream_index = self.network_node_temp_index[upstream_node]
            outlet_index = self.network_branch_outlet_index[branch.id]
            if branch.branch_type == BranchType.BUILDING:
                building = cast(Building, self.component_by_id[branch.component_id])
                if not building.constant_cop and abs(branch.mass_flow) > FLOW_TOLERANCE:
                    map_rows.append((len(matrix_rows), building, upstream_index, outlet_index))
                self._append_network_building_equation(
                    branch,
                    building,
                    upstream_index,
                    outlet_index,
                    idx_timestep,
                    matrix_rows,
                    matrix_rhs,
                )
            elif branch.branch_type == BranchType.GROUND_HEAT_EXCHANGER:
                ghe = cast(GHX, self.component_by_id[branch.component_id])
                self._append_network_ghe_equations(
                    branch,
                    ghe,
                    upstream_index,
                    outlet_index,
                    idx_timestep,
                    matrix_rows,
                    matrix_rhs,
                )
            elif branch.branch_type == BranchType.SOURCE_SINK_HEAT_EXCHANGER:
                heat_exchanger = cast(SourceSinkHeatExchanger, self.component_by_id[branch.component_id])
                self._append_network_source_sink_heat_exchanger_equation(
                    branch,
                    heat_exchanger,
                    upstream_index,
                    outlet_index,
                    idx_timestep,
                    matrix_rows,
                    matrix_rhs,
                )
            elif self.use_horizontal and branch.thermal_model_id is not None:
                horizontal = self.horizontal_by_id[branch.thermal_model_id]
                self._append_network_horizontal_equations(
                    branch,
                    horizontal,
                    upstream_index,
                    idx_timestep,
                    matrix_rows,
                    matrix_rhs,
                )
            else:
                row = np.zeros(self.network_matrix_size, dtype=float)
                row[upstream_index] = 1.0
                row[outlet_index] = -1.0
                matrix_rows.append(row)
                matrix_rhs.append(0.0)

        matrix = np.asarray(matrix_rows, dtype=float)
        rhs = np.asarray(matrix_rhs, dtype=float)
        expected_shape = (self.network_matrix_size, self.network_matrix_size)
        if matrix.shape != expected_shape:
            raise ValueError(f"Network thermal matrix has shape {matrix.shape}; expected {expected_shape}.")
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
            invalid_matrix_rows = np.unique(np.where(~np.isfinite(matrix))[0]).tolist()
            invalid_rhs_rows = np.where(~np.isfinite(rhs))[0].tolist()
            raise ValueError(
                "Network thermal matrix contains non-finite values "
                f"at matrix rows {invalid_matrix_rows} and right-hand-side rows {invalid_rhs_rows}."
            )
        result_index = idx_timestep - 1
        solution = self._solve_thermal_matrix(matrix, rhs, map_rows, result_index)

        for node_id, temperature_index in self.network_node_temp_index.items():
            self.network_node_temperatures[node_id][result_index] = solution[temperature_index]
        for branch in self.network_graph.branches.values():
            outlet_temperature = solution[self.network_branch_outlet_index[branch.id]]
            self.network_branch_outlet_temperatures[branch.id][result_index] = outlet_temperature
            upstream_temperature = solution[self.network_node_temp_index[self._network_branch_upstream_node(branch)]]
            if branch.branch_type == BranchType.BUILDING:
                building = cast(Building, self.component_by_id[branch.component_id])
                building.t_in[result_index] = upstream_temperature
                building.t_out[result_index] = outlet_temperature
            elif branch.branch_type == BranchType.GROUND_HEAT_EXCHANGER:
                ghe = cast(GHX, self.component_by_id[branch.component_id])
                borefield_inlet_index, mean_index, heat_transfer_index = self.network_ghe_indices[branch.id]
                ghe.t_in[result_index] = solution[borefield_inlet_index]
                ghe.t_out[result_index] = outlet_temperature
                ghe.t_mean[result_index] = solution[mean_index]
                ghe.q_ghe[result_index] = solution[heat_transfer_index]
            elif branch.branch_type == BranchType.SOURCE_SINK_HEAT_EXCHANGER:
                heat_exchanger = cast(SourceSinkHeatExchanger, self.component_by_id[branch.component_id])
                heat_exchanger.t_in[result_index] = upstream_temperature
                heat_exchanger.t_out[result_index] = outlet_temperature
            elif self.use_horizontal and branch.thermal_model_id is not None:
                horizontal = cast(
                    IsolatedHorizontalPipe | CoupledHorizontalPipe,
                    self.horizontal_by_id[branch.thermal_model_id],
                )
                horizontal.t_in[idx_timestep] = upstream_temperature
                for segment_number, (mean_index, heat_transfer_index, segment_outlet_index) in enumerate(
                    self.network_horizontal_indices[branch.id]
                ):
                    horizontal.t_mean_seg[segment_number, idx_timestep] = solution[mean_index]
                    if detailed:
                        horizontal.q_seg[segment_number, idx_timestep] = solution[heat_transfer_index]
                        horizontal.t_out_seg[segment_number, idx_timestep] = solution[segment_outlet_index]
                current_time_sec = horizontal.time_array[idx_timestep] * SEC_IN_HR
                previous_time_sec = horizontal.time_array[idx_timestep - 1] * SEC_IN_HR
                current_ugt = horizontal.calculate_current_ugt(current_time_sec)
                previous_ugt = horizontal.calculate_current_ugt(previous_time_sec)
                for segment_number in range(horizontal.num_segments):
                    theta = horizontal.t_mean_seg[segment_number, idx_timestep] - current_ugt
                    previous_theta = horizontal.t_mean_seg[segment_number, idx_timestep - 1] - previous_ugt
                    horizontal.dtheta_seg[segment_number, idx_timestep] = theta - previous_theta
                if detailed:
                    horizontal.t_out[idx_timestep] = horizontal.t_out_seg[-1, idx_timestep]

    @staticmethod
    def _solve_thermal_matrix(
        matrix: np.ndarray, rhs: np.ndarray, map_rows: list[tuple[int, Building, int, int]], result_index: int
    ) -> np.ndarray:
        """Close each building's heat balance against its bounded performance curves at the solved inlet."""
        # The first solve uses the previous inlet. Update only building rows so ground and pipe history advance once.
        for _ in range(12):
            solution = np.linalg.solve(matrix, rhs)
            converged = True
            for row, building, inlet, outlet in map_rows:
                temperature = solution[inlet]
                slope, intercept = building.calc_r1_r2(temperature, result_index)
                capacity_rate = -matrix[row, outlet]
                residual = capacity_rate * (temperature - solution[outlet]) + slope * temperature + intercept
                load = building.htg_vals[result_index] + building.clg_vals[result_index]
                if abs(residual) <= 1e-7 + 1e-12 * load:
                    continue
                matrix[row, inlet] = capacity_rate + slope
                rhs[row] = -intercept
                converged = False
            if converged:
                return solution
        raise ValueError(f"Heat pump heat balance did not converge at time step {result_index + 1}.")

    def _mass_flow_driven_prescriptions(self, building_flows: dict[str, float]) -> tuple[dict[str, float], float]:
        """Create prescribed branch flows without using pressure to allocate flow."""
        prescribed_flows = dict(building_flows)
        aggregate_building_flow = sum(abs(value) for value in building_flows.values())

        if self.network_type == NetworkType.ONE_PIPE:
            multiplier = float(self.network_mass_flow_control["distribution_flow_multiplier"])
            minimum_flow = float(self.network_mass_flow_control["minimum_distribution_mass_flow_rate_kg_per_s"])
            distribution_flow = max(multiplier * aggregate_building_flow, minimum_flow)
            for branch in self.network_graph.branches.values():
                if branch.branch_type in (
                    BranchType.SOURCE_SINK_HEAT_EXCHANGER,
                    BranchType.PIPE,
                    BranchType.PUMP,
                ):
                    prescribed_flows[branch.id] = distribution_flow
            for ghe in self.ground_heat_exchangers:
                branch = self.network_branch_by_component[ghe.ID]
                prescribed_flows[branch.id] = min(distribution_flow, ghe.mass_flow_ghe_design)
            for bypass in (
                branch for branch in self.network_graph.branches.values() if branch.branch_type == BranchType.BYPASS
            ):
                device = next(
                    branch
                    for branch in self.network_graph.branches.values()
                    if branch.id != bypass.id
                    and branch.node_a == bypass.node_a
                    and branch.node_b == bypass.node_b
                    and branch.component_id is not None
                )
                bypass_flow = distribution_flow - prescribed_flows[device.id]
                if bypass_flow < -MASS_BALANCE_TOLERANCE:
                    raise ValueError(
                        f"One-pipe distribution flow {distribution_flow:.6g} kg/s is below the prescribed flow "
                        f"{prescribed_flows[device.id]:.6g} kg/s for component '{device.component_id}'."
                    )
                prescribed_flows[bypass.id] = max(0.0, bypass_flow)
            return prescribed_flows, distribution_flow

        total_building_flow = sum(building_flows.values())
        total_ghe_design_flow = sum(ghe.mass_flow_ghe_design for ghe in self.ground_heat_exchangers)
        if total_ghe_design_flow <= 0.0:
            raise ValueError("Mass-flow-driven GHE allocation requires positive total GHE design flow.")
        for ghe in self.ground_heat_exchangers:
            branch = self.network_branch_by_component[ghe.ID]
            prescribed_flows[branch.id] = total_building_flow * ghe.mass_flow_ghe_design / total_ghe_design_flow

        return prescribed_flows, aggregate_building_flow

    def solve_network_system(self, detailed: bool = True) -> None:
        t_start = time.perf_counter()
        self.nbh_total = sum(ghe.nbh for ghe in self.ground_heat_exchangers)
        average_ugt = sum(ghe.ghe_manager.soil.ugt * ghe.nbh / self.nbh_total for ghe in self.ground_heat_exchangers)
        # The first control and stagnant-node calculations read slot zero before overwriting it.
        for temperatures in self.network_node_temperatures.values():
            temperatures[0] = average_ugt
        for exchanger in self.heat_exchangers:
            exchanger.t_in[0] = average_ugt
            exchanger.was_running_last_time = False
        for building in self.buildings:
            building.t_in[0] = average_ugt
            building.update_cp(self.fluid.cp)
            if self.constant_cop:
                building.generate_constant_cop_loads(average_ugt)

        self.pump_power_loop.fill(0.0)
        for pump_flow in self.network_pump_mass_flow_history.values():
            pump_flow.fill(0.0)
        for pump_power in self.network_pump_power_history.values():
            pump_power.fill(0.0)
        for pressure_loss in self.horizontal_pressure_losses.values():
            pressure_loss.fill(0.0)
        for idx_timestep in range(1, self.num_timesteps + 1):
            controlled_flows: dict[str, float] = {}
            equipment_losses: dict[str, float] = {}
            for building in self.buildings:
                previous_index = 0 if idx_timestep == 1 else idx_timestep - 2
                magnitude = building.calc_mass_flow_rate(building.t_in[previous_index], idx_timestep - 1)
                building.mass_bldg = magnitude
                building.mass_bldg_array[idx_timestep - 1] = building.mass_bldg
                branch = self.network_branch_by_component[building.ID]
                if branch.hydraulic_type == HydraulicType.CONTROLLED_FLOW:
                    controlled_flows[branch.id] = building.mass_bldg
                    if self.network_type == NetworkType.TWO_PIPE:
                        equipment_losses[branch.id] = building.equipment_pressure_loss(idx_timestep - 1)

            reported_network_flow = sum(abs(value) for value in controlled_flows.values())
            controlled_flows, reported_network_flow = self._mass_flow_driven_prescriptions(controlled_flows)

            try:
                self.network_graph.solve_hydraulics(
                    density=self.fluid.rho,
                    dynamic_viscosity=self.fluid.mu,
                    controlled_flows=controlled_flows,
                    equipment_losses=equipment_losses,
                )
            except ValueError as error:
                raise ValueError(f"Hydraulic solve failed at timestep {idx_timestep}: {error}") from error
            for horizontal_id, branch in self.network_branch_by_horizontal_id.items():
                self.horizontal_pressure_losses[horizontal_id][idx_timestep - 1] = abs(
                    branch.passive_pressure_drop(branch.mass_flow, self.fluid.rho, self.fluid.mu)
                )
            for ghe in self.ground_heat_exchangers:
                branch = self.network_branch_by_component[ghe.ID]
                ghe.mass_flow_ghe = branch.mass_flow
                ghe.m_ghe_array[idx_timestep - 1] = branch.mass_flow
            for branch_id, pump_flow in self.network_pump_mass_flow_history.items():
                branch = self.network_graph.branches[branch_id]
                pump_flow[idx_timestep - 1] = abs(branch.mass_flow)
                self.network_pump_power_history[branch_id][idx_timestep - 1] = branch.pump_power
            self.pump_power_loop[idx_timestep - 1] = sum(
                branch.pump_power for branch in self.network_graph.branches.values()
            )
            self.m_flow_loop[idx_timestep - 1] = reported_network_flow
            self._solve_network_thermal(idx_timestep, detailed)

            if (idx_timestep - 1) % 730 == 0 or idx_timestep == self.num_timesteps:
                elapsed = time.perf_counter() - t_start
                percent = idx_timestep / self.num_timesteps * 100.0
                print(
                    f"  Progress: {idx_timestep}/{self.num_timesteps} ({percent:.1f}%) | Elapsed time: {elapsed:.2f}s",
                    end="\r",
                    flush=True,
                )
        print(f"\n--- Network solver finished in {time.perf_counter() - t_start:.2f} seconds! ---")

    def solve_system_standard(self, detailed: bool = True) -> None:
        self.solve_network_system(detailed=detailed)

    def calc_energy(self):
        if self.loop_config == CentralLoopType.NETWORK:
            return
        self.pump_power_loop = (
            self.m_flow_loop
            / (self.fluid.rho * self.loop_pump_efficiency)
            * self.loop_design_pressure_loss_per_meter
            * self.loop_length
        )

    def calc_energy_ghe(self):
        """Calculate configured local GHE circulation-pump power."""
        for this_comp in self.components:
            if this_comp.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                this_comp.calc_pump_power()
                this_comp.calc_pressure_loss()

    def get_total_energy_consumption(self):
        self.calc_energy()
        self.calc_energy_ghe()
        time_differences = np.diff(self.time_array)
        total_energy = np.sum(self.pump_power_loop * time_differences)
        for this_comp in self.components:
            this_comp.calc_energy()
            if this_comp.comp_type == SimCompType.BUILDING:
                total_energy += np.sum(this_comp.power_hp_tot * time_differences)
                total_energy += np.sum(this_comp.power_circ_pump * time_differences)
            elif this_comp.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                total_energy += np.sum(this_comp.P_ghe_cp * time_differences)
        return total_energy

    def create_output(
        self,
        output_path: Path,
        output_path_2: Path | None = None,
        output_path_coordinates: Path | None = None,
    ):
        output_columns: dict[str, Any] = {}

        network_q_net_bldg_tot = np.zeros(self.num_timesteps, dtype=float)
        network_q_net_bldg_source_side_tot = np.zeros(self.num_timesteps, dtype=float)
        network_q_net_ghe_tot = np.zeros(self.num_timesteps, dtype=float)
        aggregate_building_pump_flow = np.zeros(self.num_timesteps, dtype=float)
        total_building_pump_power = np.zeros(self.num_timesteps, dtype=float)
        total_ghe_pump_power = np.zeros(self.num_timesteps, dtype=float)

        self.calc_energy()
        self.calc_energy_ghe()

        for this_comp in self.components:
            this_comp.calc_energy()

        for this_comp in self.components:
            if this_comp.comp_type == SimCompType.BUILDING:
                output_columns[csv_columns.ENTERING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_in
                output_columns[csv_columns.EXITING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_out
                output_columns[csv_columns.HEATING_LOAD.for_object(this_comp.name)] = this_comp.htg_vals
                output_columns[csv_columns.COOLING_LOAD.for_object(this_comp.name)] = this_comp.clg_vals
                output_columns[csv_columns.NET_BUILDING_LOAD.for_object(this_comp.name)] = this_comp.q_net
                building_branch = self.network_branch_by_component[this_comp.ID]
                building_pump_flow = self.network_pump_mass_flow_history[building_branch.id]
                output_columns[csv_columns.PUMP_MASS_FLOW_RATE.for_object(this_comp.name)] = building_pump_flow
                aggregate_building_pump_flow += building_pump_flow
                network_q_net_bldg_tot += this_comp.q_net
                output_columns[csv_columns.HEATING_HEAT_PUMP_POWER.for_object(this_comp.name)] = this_comp.power_hp_htg
                output_columns[csv_columns.HEATING_HEAT_PUMP_COP.for_object(this_comp.name)] = this_comp.cop_hp_htg
                output_columns[csv_columns.HEATING_HEAT_PUMP_REQUIRED_PART_LOAD_RATIO.for_object(this_comp.name)] = (
                    this_comp.required_plr_hp_htg
                )
                output_columns[csv_columns.COOLING_HEAT_PUMP_POWER.for_object(this_comp.name)] = this_comp.power_hp_clg
                output_columns[csv_columns.COOLING_HEAT_PUMP_COP.for_object(this_comp.name)] = this_comp.cop_hp_clg
                output_columns[csv_columns.COOLING_HEAT_PUMP_REQUIRED_PART_LOAD_RATIO.for_object(this_comp.name)] = (
                    this_comp.required_plr_hp_clg
                )
                output_columns[csv_columns.TOTAL_HEAT_PUMP_POWER.for_object(this_comp.name)] = this_comp.power_hp_tot
                if self.network_type == NetworkType.ONE_PIPE:
                    building_pump_power = this_comp.power_circ_pump
                else:
                    building_pump_power = self.network_pump_power_history[building_branch.id]
                output_columns[csv_columns.PUMP_POWER.for_object(this_comp.name)] = building_pump_power
                total_building_pump_power += building_pump_power
                output_columns[csv_columns.TOTAL_PRESSURE_LOSS.for_object(this_comp.name)] = this_comp.pressure_loss

                q_src_clg = this_comp.clg_vals + this_comp.power_hp_clg
                q_src_htg = this_comp.htg_vals - this_comp.power_hp_htg
                q_src_net = q_src_htg - q_src_clg

                output_columns[csv_columns.SOURCE_SIDE_COOLING_HEAT_TRANSFER_RATE.for_object(this_comp.name)] = (
                    q_src_clg
                )
                output_columns[csv_columns.SOURCE_SIDE_HEATING_HEAT_TRANSFER_RATE.for_object(this_comp.name)] = (
                    q_src_htg
                )
                output_columns[csv_columns.SOURCE_SIDE_NET_HEAT_TRANSFER_RATE.for_object(this_comp.name)] = q_src_net
                network_q_net_bldg_source_side_tot += q_src_net

        for this_comp in self.components:
            if this_comp.comp_type == SimCompType.GROUND_HEAT_EXCHANGER:
                output_columns[csv_columns.ENTERING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_in
                output_columns[csv_columns.EXITING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_out
                if self.loop_config in (CentralLoopType.ONEPIPE, CentralLoopType.TWOPIPE):
                    output_columns[csv_columns.MIXED_LOOP_EXITING_FLUID_TEMPERATURE.for_object(this_comp.name)] = (
                        this_comp.t_mix_out
                    )
                output_columns[csv_columns.MEAN_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_mean
                output_columns[csv_columns.HEAT_TRANSFER_RATE_PER_LENGTH.for_object(this_comp.name)] = this_comp.q_ghe
                output_columns[csv_columns.HEAT_TRANSFER_RATE.for_object(this_comp.name)] = (
                    this_comp.q_ghe * this_comp.nbh * this_comp.height
                )
                output_columns[csv_columns.NETWORK_BRANCH_MASS_FLOW_RATE.for_object(this_comp.name)] = (
                    this_comp.m_ghe_array
                )
                output_columns[csv_columns.TOTAL_PRESSURE_LOSS.for_object(this_comp.name)] = this_comp.pressure_loss
                output_columns[csv_columns.PRESSURE_LOSS_PER_LENGTH.for_object(this_comp.name)] = (
                    this_comp.pressure_loss_per_length
                )
                if this_comp.circulation_pump is not None:
                    output_columns[csv_columns.PUMP_MASS_FLOW_RATE.for_object(this_comp.name)] = (
                        this_comp.pump_mass_flow
                    )
                    output_columns[csv_columns.LOCAL_RECIRCULATION_FLOW_RATE.for_object(this_comp.name)] = (
                        this_comp.local_recirculation_flow
                    )
                    output_columns[csv_columns.PUMP_POWER.for_object(this_comp.name)] = this_comp.P_ghe_cp
                    total_ghe_pump_power += this_comp.P_ghe_cp
                network_q_net_ghe_tot += this_comp.q_ghe * this_comp.nbh * this_comp.height

        for this_comp in self.components:
            if this_comp.comp_type == SimCompType.SOURCE_SINK_HEAT_EXCHANGER:
                output_columns[csv_columns.ENTERING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_in
                output_columns[csv_columns.CONTROL_ENTERING_FLUID_TEMPERATURE.for_object(this_comp.name)] = (
                    this_comp.control_t_in
                )
                output_columns[csv_columns.EXITING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_out
                output_columns[csv_columns.OPERATING_STATUS.for_object(this_comp.name)] = this_comp.operating
                output_columns[csv_columns.HEAT_TRANSFER_RATE.for_object(this_comp.name)] = (
                    this_comp.operating * self.m_flow_loop * self.fluid.cp * (this_comp.t_out - this_comp.t_in)
                )

        for this_comp in self.components:
            if this_comp.comp_type in (SimCompType.ISOLATED_HORIZONTAL_PIPE, SimCompType.COUPLED_HORIZONTAL_PIPE):
                # Add [1:] to slice off the 0th hour and match the DataFrame length
                output_columns[csv_columns.ENTERING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_in[1:]

                # Loop through the dynamic array to print each segment's details
                for k in range(this_comp.num_segments):
                    output_columns[csv_columns.segment_exiting_fluid_temperature(k + 1).for_object(this_comp.name)] = (
                        this_comp.t_out_seg[k, 1:]
                    )
                    output_columns[csv_columns.segment_heat_transfer_rate(k + 1).for_object(this_comp.name)] = (
                        this_comp.q_seg[k, 1:]
                    )

                output_columns[csv_columns.EXITING_FLUID_TEMPERATURE.for_object(this_comp.name)] = this_comp.t_out[1:]
                horizontal_pressure_loss = self.horizontal_pressure_losses[this_comp.name]
                horizontal_branch = self.network_branch_by_horizontal_id[this_comp.name]
                output_columns[csv_columns.TOTAL_PRESSURE_LOSS.for_object(this_comp.name)] = horizontal_pressure_loss
                output_columns[csv_columns.PRESSURE_LOSS_PER_LENGTH.for_object(this_comp.name)] = (
                    horizontal_pressure_loss / horizontal_branch.length
                )
        distribution_pump_power = np.zeros(self.num_timesteps, dtype=float)
        if self.distribution_pump_branch is not None:
            distribution_branch_id = self.distribution_pump_branch.id
            distribution_pump_power = self.network_pump_power_history[distribution_branch_id]
            output_columns[csv_columns.DISTRIBUTION_PUMP_MASS_FLOW_RATE.for_object(csv_columns.NETWORK)] = (
                self.network_pump_mass_flow_history[distribution_branch_id]
            )
            output_columns[csv_columns.DISTRIBUTION_PUMP_POWER.for_object(csv_columns.NETWORK)] = (
                distribution_pump_power
            )
        output_columns[csv_columns.AGGREGATE_BUILDING_PUMP_MASS_FLOW_RATE.for_object(csv_columns.NETWORK)] = (
            aggregate_building_pump_flow
        )
        output_columns[csv_columns.TOTAL_BUILDING_PUMP_POWER.for_object(csv_columns.NETWORK)] = (
            total_building_pump_power
        )
        output_columns[csv_columns.TOTAL_GHE_PUMP_POWER.for_object(csv_columns.NETWORK)] = total_ghe_pump_power
        output_columns[csv_columns.TOTAL_NETWORK_PUMP_POWER.for_object(csv_columns.NETWORK)] = (
            total_building_pump_power + total_ghe_pump_power + distribution_pump_power
        )
        output_columns[csv_columns.output_column(csv_columns.NETWORK, "Total Building Net Heat Transfer Rate", "W")] = (
            network_q_net_bldg_tot
        )
        total_building_source_side_column = csv_columns.TOTAL_BUILDING_NET_SOURCE_SIDE_HEAT_TRANSFER_RATE.for_object(
            csv_columns.NETWORK
        )
        output_columns[total_building_source_side_column] = network_q_net_bldg_source_side_tot
        output_columns[csv_columns.output_column(csv_columns.NETWORK, "Total GHE Heat Transfer Rate", "W")] = (
            network_q_net_ghe_tot
        )

        # print("\n===== OUTPUT LENGTH CHECK =====")
        # print("Index length =", len(self.time_array[1:]))
        #
        # for key, value in output_columns.items():
        #     try:
        #         print(key, "->", len(value))
        #     except TypeError:
        #         print(key, "-> scalar")
        #
        # print("===============================\n")

        output_data = pd.DataFrame(output_columns, index=self.time_array[1:])
        output_data.index.name = csv_columns.ELAPSED_TIME.for_object(csv_columns.SIMULATION)

        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True)
        output_data.to_csv(output_path, float_format="%0.4f")
        if output_path_2 is not None:
            if self.search_method in ("global_bupcrs", "global_bupcrs_br", "global_rowwise"):
                selection_name = "Borefield Layout Selection"
                objective_unit = "C"
            else:
                selection_name = "Borehole Count Selections"
                objective_unit = "m"
            output_data = pd.DataFrame()
            output_data.index.name = csv_columns.output_column(csv_columns.SEARCH, "Iteration", "-")
            output_data[csv_columns.output_column(csv_columns.SEARCH, selection_name, "-")] = self.nbh_selections
            output_data[csv_columns.output_column(csv_columns.SEARCH, "Excess Temperature", "C")] = (
                self.excess_temperatures
            )
            output_data[csv_columns.output_column(csv_columns.SEARCH, "Total Borehole Count", "-")] = self.nbh_values
            output_data[csv_columns.output_column(csv_columns.SEARCH, "Total Drilling Length", "m")] = (
                self.total_drilling_values
            )
            output_data[csv_columns.output_column(csv_columns.SEARCH, "Objective Function Value", objective_unit)] = (
                self.objective_function_values
            )
            output_data[csv_columns.output_column(csv_columns.SEARCH, "Borehole Height", "m")] = self.borehole_heights
            if self.search_method == "nelder_mead":
                output_data[csv_columns.output_column(csv_columns.SEARCH, "Angles", "rad")] = self.angles
                output_data[csv_columns.output_column(csv_columns.SEARCH, "Borehole Count Vectors", "-")] = (
                    self.nbh_vectors
                )
            if not output_path_2.parent.exists():
                output_path_2.parent.mkdir(parents=True)
            output_data.to_csv(output_path_2, float_format="%0.4f")
        if output_path_coordinates is not None:
            with open(output_path_coordinates, "w", encoding="utf-8") as output_file:
                json.dump(self.coordinate_locations, output_file)
