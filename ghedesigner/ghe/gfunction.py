from math import log
from pathlib import Path
from typing import cast

import numpy as np
import pygfunction as gt
from pygfunction.boreholes import Borehole
from pygfunction.enums import PipeType as PygBHType
from pygfunction.gfunction import gFunction
from scipy.interpolate import interp1d, lagrange

from ghedesigner.enums import BHType
from ghedesigner.ghe.helical_g_curve import HelicalGCurve
from ghedesigner.utilities import read_csv_column

pyg_bh_type_map = {
    BHType.SINGLEUTUBE.name: PygBHType.SINGLE_UTUBE.name,
    BHType.DOUBLEUTUBESERIES.name: PygBHType.DOUBLE_UTUBE_SERIES.name,
    BHType.DOUBLEUTUBEPARALLEL.name: PygBHType.DOUBLE_UTUBE_PARALLEL.name,
    BHType.COAXIAL.name: PygBHType.COAXIAL_ANNULAR_OUT.name,
}


def calculate_g_function(
    m_flow_borehole,
    bh_type: BHType,
    time_values,
    coordinates,
    borehole,
    fluid,
    pipe,
    grout,
    soil,
    boundary_condition="MIFT",
):
    match bh_type:
        case BHType.SINGLEUTUBE | BHType.DOUBLEUTUBESERIES | BHType.DOUBLEUTUBEPARALLEL:
            r_inner = pipe.r_in
            r_outer = pipe.r_out
        case BHType.COAXIAL:
            # converting to pygfunction coaxial pipe conventions
            # this assumes the pipe (not annulus) is the inlet
            r_inner = [pipe.r_in[0], pipe.r_out[0]]
            r_outer = [pipe.r_in[1], pipe.r_out[1]]
        case _:
            raise ValueError(f"bhe_type {bh_type} is not supported")

    # setup options
    # none of these were ever used or even exposed for users to access them. hardcoding them here until needed.
    solver = "equivalent"
    disp = False
    n_segments = 8
    end_length_ratio = 0.02

    options = {
        "nSegments": n_segments,
        "segment_ratios": gt.utilities.segment_ratios(nSegments=n_segments, end_length_ratio=end_length_ratio),
        "disp": disp,
    }

    nbh = len(coordinates)
    m_flow_network = nbh * m_flow_borehole

    g_func = gFunction.from_static_params(
        H=borehole.H,
        D=borehole.D,
        r_b=borehole.r_b,
        x=[x for x, _ in coordinates],
        y=[y for _, y in coordinates],
        alpha=soil.alpha,
        options=options,
        method=solver,
        boundary_condition=boundary_condition,
        k_p=pipe.k,
        k_s=soil.k,
        k_g=grout.k,
        epsilon=pipe.roughness,
        fluid_str=fluid.name,
        fluid_concentration_pct=fluid.concentration_percent,
        pos=pipe.pos,
        r_in=r_inner,
        r_out=r_outer,
        pipe_type_str=PygBHType[pyg_bh_type_map[bh_type.name]].name,
        m_flow_network=m_flow_network,
    )

    g_func_vals = g_func.evaluate_g_function(time_values)

    return g_func_vals


def load_helical_g_curve(
    file_path: str | Path,
    length_m: float,
    soil_alpha: float,
    g_column: str | int,
    log_time_column: str | int | None = None,
    time_seconds_column: str | int | None = None,
) -> HelicalGCurve:
    """
    Read an externally computed (e.g. COMSOL) single helical coil g-function from a CSV file.

    The time axis is either dimensionless ln(t/ts) (``log_time_column``) or elapsed time in seconds
    (``time_seconds_column``), which is converted using ts = H^2 / (9 alpha) for the coil length ``length_m``.
    """
    if (log_time_column is None) == (time_seconds_column is None):
        raise ValueError("Exactly one of a log-time column or a time-in-seconds column must be given")
    g_values = np.asarray(read_csv_column(file_path, g_column), dtype=float)
    if log_time_column is not None:
        log_time = np.asarray(read_csv_column(file_path, log_time_column), dtype=float)
    else:
        seconds = np.asarray(read_csv_column(file_path, cast(str | int, time_seconds_column)), dtype=float)
        if np.any(seconds <= 0.0):
            raise ValueError("Helical g-function times must be positive")
        ts = length_m**2 / (9.0 * soil_alpha)
        log_time = np.log(seconds / ts)
    return HelicalGCurve(log_time=log_time, g=g_values, length_m=length_m)


# finite line source responses keyed by (length, burial depth, diffusivity, times), then by distance
_fls_cache: dict[tuple, dict[float, np.ndarray]] = {}
_FLS_CACHE_MAX_ENTRIES = 8


def uniform_heat_rate_interaction(
    coordinates: list, h: float, depth: float, r_b: float, alpha: float, time_values: np.ndarray
) -> np.ndarray:
    """
    Field-average coil-to-coil interaction g-function for equal, uniform heat rates:

        g_interaction(t) = (1/N) sum_i sum_{j != i} FLS(t, d_ij)

    where FLS is the finite line source response between two equivalent vertical line sources of length ``h`` buried
    at ``depth`` and ``d_ij`` apart (pygfunction, real and image sources, evaluated point-wise). The FLS between two
    equal sources depends only on their distance, so pairs are grouped by unique distance.
    """
    n = len(coordinates)
    time_values = np.asarray(time_values, dtype=float)
    if n <= 1:
        return np.zeros_like(time_values)
    points = np.asarray(coordinates, dtype=float)
    i_idx, j_idx = np.triu_indices(n, k=1)
    distances = np.hypot(points[i_idx, 0] - points[j_idx, 0], points[i_idx, 1] - points[j_idx, 1])
    # group pair distances to 1 micrometre; neighbors closer than the coil radius are evaluated at the radius
    unique_distances, pair_counts = np.unique(np.round(np.maximum(distances, r_b), 6), return_counts=True)

    # sizing searches evaluate many fields sharing the same spacings, so cache the response per distance
    cache = _fls_cache.setdefault((h, depth, alpha, time_values.tobytes()), {})
    missing = np.array([d for d in unique_distances if d not in cache], dtype=float)
    if missing.size:
        values = np.atleast_2d(
            gt.heat_transfer.finite_line_source_vectorized(time_values, alpha, missing, h, depth, h, depth)
        )
        for d, row in zip(missing, values):
            cache[float(d)] = np.asarray(row, dtype=float)
    if len(_fls_cache) > _FLS_CACHE_MAX_ENTRIES:
        _fls_cache.pop(next(iter(_fls_cache)))

    # each unordered pair contributes to both coils
    total = sum(2.0 * count * cache[float(d)] for d, count in zip(unique_distances, pair_counts))
    return np.asarray(total, dtype=float) / n


def calc_helical_field_g_function(
    curve: HelicalGCurve,
    coordinates: list,
    depth: float,
    r_b: float,
    alpha: float,
) -> np.ndarray:
    """
    Field g-function for helical coils from a single-coil g-function plus the coil-to-coil interaction:

        g_field = g_single_coil + (1/N) sum_i sum_{j != i} FLS(t, d_ij)

    The external single-coil curve is computed with a uniform heat rate, so the interaction uses the same boundary
    condition. Under uniform heat rates the field response is exactly each coil's own response plus the finite line
    source responses of its neighbors, so this superposition introduces no boundary-condition mismatch; the only
    approximation is representing each neighboring coil as an equivalent vertical line source of the same length and
    burial depth. It is evaluated directly at the external curve's times. For a single coil the interaction is zero.
    """
    g_single = curve.g.copy()
    if len(coordinates) <= 1:
        return g_single

    ts = curve.length_m**2 / (9.0 * alpha)
    time_values = np.exp(curve.log_time) * ts
    interaction = uniform_heat_rate_interaction(coordinates, curve.length_m, depth, r_b, alpha, time_values)
    tolerance = 1.0e-9
    if not (np.all(np.isfinite(interaction)) and np.min(interaction) >= -tolerance):
        raise ValueError("Failed to compute a valid coil-to-coil interaction for the helical field")
    return g_single + np.maximum(interaction, 0.0)


def calc_g_func_for_multiple_lengths(
    b: float,
    h_values: list,
    r_b,
    depth,
    m_flow_borehole,
    bhe_type: BHType,
    log_time,
    coordinates,
    fluid,
    pipe,
    grout,
    soil,
):
    if bhe_type == BHType.HELICAL:
        # Helical coils use the external single-coil g-function (with field interaction) at their fixed length,
        # on the external curve's own time points.
        curve = cast(HelicalGCurve, pipe.helical_g)
        for h in h_values:
            curve.check_length(h)
        g_field = calc_helical_field_g_function(curve, coordinates, depth, r_b, soil.alpha)
        return GFunction(
            b=b,
            d=depth,
            r_b_values={curve.length_m: r_b},
            g_lts={curve.length_m: g_field.tolist()},
            log_time=curve.log_time.tolist(),
            bore_locations=coordinates,
        )

    r_b_values = dict.fromkeys(h_values, r_b)
    g_lts_values = {}

    alpha = soil.k / soil.rho_cp

    for h in h_values:
        borehole = Borehole(h, depth, r_b, 0.0, 0.0)

        ts = h**2 / (9.0 * alpha)  # Bore field characteristic time
        time_values = np.exp(log_time) * ts

        g_lts_values[h] = calculate_g_function(
            m_flow_borehole,
            bhe_type,
            time_values,
            coordinates,
            borehole,
            fluid,
            pipe,
            grout,
            soil,
        ).tolist()

    # Initialize the gFunction object
    return GFunction(
        b=b, r_b_values=r_b_values, d=depth, g_lts=g_lts_values, log_time=log_time, bore_locations=coordinates
    )


class GFunction:
    def __init__(
        self,
        b: float,
        d: float,
        r_b_values: dict,
        g_lts: dict,
        log_time: list,
        bore_locations: list,
    ) -> None:
        self.B: float = b  # a B spacing in the borefield
        # r_b (borehole radius) value keyed by height
        self.r_b_values: dict = r_b_values
        self.d: float = d  # burial depth
        self.g_lts: dict = g_lts  # g-functions (LTS) keyed by height
        # ln(t/ts) values that apply to all the heights
        self.log_time: list = log_time
        # (x, y) coordinates of boreholes
        self.bore_locations: list = bore_locations
        # self.time: dict = {}  # the time values in years

        # an interpolation table for B/H ratios, D, r_b (used in the method
        # g_function_interpolation)
        self.interpolation_table: dict = {}

    def g_function_interpolation(self, b_over_h: float, kind="default"):
        # the g-functions are stored in a dictionary based on heights, so an
        # equivalent height can be found
        h_eq = 1 / b_over_h * self.B

        tolerance = 0.001

        # Determine if we are out of range and need to extrapolate
        height_values = list(self.g_lts.keys())
        # If we are close to the outer bounds, then set H_eq as outer bounds
        close_tolerance = 1.0e-6
        if abs(h_eq - max(height_values)) < close_tolerance:
            h_eq = max(height_values)
        if abs(h_eq - min(height_values)) < close_tolerance:
            h_eq = min(height_values)

        if min(height_values) <= h_eq <= max(height_values) or abs(min(height_values) - h_eq) < tolerance:
            fill_value = ""
        else:
            fill_value = "extrapolate"

        # if the interpolation kind is default, use what we know about the
        # accuracy of interpolation to choose a technique

        if kind == "default":
            num_curves = len(height_values)
            if num_curves >= 5:  # noqa: PLR2004
                kind = "cubic"
            elif num_curves >= 3:  # noqa: PLR2004
                kind = "quadratic"
            elif num_curves == 2:  # noqa: PLR2004
                kind = "linear"
            elif (h_eq - height_values[0]) / height_values[0] < tolerance or min(height_values) - h_eq < tolerance:
                g_function = self.g_lts[height_values[0]]
                rb = self.r_b_values[height_values[0]]
                return g_function, rb, self.d, h_eq
            else:
                raise ValueError(
                    "The interpolation requires two g-function curves if the requested B/H is not already computed."
                )

        # Automatically adjust interpolation if necessary
        # Lagrange also needs 2
        interpolation_kinds = {"linear": 2, "quadratic": 3, "cubic": 4, "lagrange": 2}
        curves_by_kind = {2: "linear", 3: "quadratic", 4: "cubic"}
        if len(height_values) < 2:  # noqa: PLR2004
            raise ValueError("Interpolation requires two g-function curves.")
        else:
            # If the number of required curves for the interpolation type is
            # greater than what is available, reduce the interpolation type
            required_curves = interpolation_kinds[kind]
            if required_curves > len(height_values):
                kind = curves_by_kind[len(height_values)]

        # if the interpolation table is not yet know, build it
        if len(self.interpolation_table) == 0:
            # create an interpolation for the g-function which takes the height
            # (or equivalent height) as an input the g-function needs to be
            # interpolated at each point in dimensionless time
            self.interpolation_table["g"] = []
            for i, _ in enumerate(self.log_time):
                x = []
                y = []
                for key in self.g_lts:
                    height_value = float(key)
                    g_value = self.g_lts[key][i]
                    x.append(height_value)
                    y.append(g_value)
                f = lagrange(x, y) if kind == "lagrange" else interp1d(x, y, kind=kind, fill_value=fill_value)
                self.interpolation_table["g"].append(f)
            # create interpolation tables for 'D' and 'r_b' by height
            keys = list(self.r_b_values.keys())
            height_values_2 = []
            rb_values: list = []
            for h in keys:
                height_values_2.append(float(h))
                rb_values.append(self.r_b_values[h])
            if kind == "lagrange":
                rb_f = lagrange(height_values_2, rb_values)
            else:
                # interpolation function for rb values by H equivalent
                rb_f = interp1d(height_values_2, rb_values, kind=kind, fill_value=fill_value)
            self.interpolation_table["rb"] = rb_f

        # create the g-function by interpolating at each ln(t/ts) value
        rb_value = self.interpolation_table["rb"](h_eq)
        g_function_l = []
        for i in range(len(self.log_time)):
            f = self.interpolation_table["g"][i]
            g = f(h_eq).tolist()
            g_function_l.append(g)
        return g_function_l, rb_value, self.d, h_eq

    @staticmethod
    def borehole_radius_correction(g_function: list, rb: float, rb_star: float):
        r"""
        Correct the borehole radius. From paper 3 of Eskilson 1987.
        .. math::
            g(\dfrac{t}{t_s}, \dfrac{r_b^*}{H}) =
            g(\dfrac{t}{t_s}, \dfrac{r_b}{H}) - ln(\dfrac{r_b^*}{r_b})
        Parameters
        ----------
        g_function: list
            A g-function
        rb: float
            The current borehole radius
        rb_star: float
            The borehole radius that is being corrected to
        Returns
        -------
        g_function_corrected: list
            A corrected g_function
        """
        g_function_corrected = [g - log(rb_star / rb) for g in g_function]
        return g_function_corrected
