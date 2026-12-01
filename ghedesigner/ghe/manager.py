from time import time
from typing import cast

from numpy import array, average, clip, exp, ndarray
from pygfunction.boreholes import Borehole

from ghedesigner.constants import DEG_TO_RAD, MONTHS_IN_YEAR
from ghedesigner.enums import BHType, DesignGeomType, SimCompType, TimestepType
from ghedesigner.ghe.boreholes.single_u_borehole import SingleUTube
from ghedesigner.ghe.coordinates import rectangle
from ghedesigner.ghe.design.base import DesignBase
from ghedesigner.ghe.design.birectangle import DesignBiRectangle, GeometricConstraintsBiRectangle
from ghedesigner.ghe.design.birectangle_constrained import (
    DesignBiRectangleConstrained,
    GeometricConstraintsBiRectangleConstrained,
)
from ghedesigner.ghe.design.bizoned import DesignBiZoned, GeometricConstraintsBiZoned
from ghedesigner.ghe.design.near_square import DesignNearSquare, GeometricConstraintsNearSquare
from ghedesigner.ghe.design.rectangle import DesignRectangle, GeometricConstraintsRectangle
from ghedesigner.ghe.design.rowwise import DesignRowWise, GeometricConstraintsRowWise
from ghedesigner.ghe.gfunction import (
    calc_g_func_for_multiple_lengths,
    calculate_g_function,
    load_helical_g_curve,
)
from ghedesigner.ghe.ground_heat_exchangers import GHE
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.ghe.shape import get_area
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.utilities import (
    borehole_spacing,
    combine_sts_lts,
    eskilson_log_times,
    get_hourly_undisturbed_ground_temperature,
    get_loads,
)


class GroundHeatExchanger:  # TODO: Rename this.  Just GHEDesignerManager?  GHEDesigner?
    def __init__(
        self,
        grout_conductivity: float,
        grout_rho_cp: float,
        soil_conductivity: float,
        soil_rho_cp: float,
        soil_undisturbed_temperature: float | None,
        borehole_buried_depth: float,
        borehole_radius: float,
        pipe_arrangement_type: BHType,
        pipe_parameters: dict,
        fluid_name: str = "Water",
        fluid_concentration_percent: float = 0.0,
        fluid_temperature: float = 20.0,
        soil_hourly_undisturbed_temperature: list[float] | None = None,
    ) -> None:
        self.fluid = Fluid(fluid_name, fluid_temperature, fluid_concentration_percent)
        self.grout = Grout(grout_conductivity, grout_rho_cp)
        self.soil = Soil(
            soil_conductivity,
            soil_rho_cp,
            soil_undisturbed_temperature,
            ugt_hourly=soil_hourly_undisturbed_temperature,
        )
        if pipe_arrangement_type == BHType.HELICAL:
            params = ["effective_borehole_resistance", "g_curve"]
            if not all(x in pipe_parameters for x in params):
                raise ValueError(f"pipe_arrangement_type of {pipe_arrangement_type!s} requires these inputs: {params}")
            self.pipe = Pipe.init_helical(**pipe_parameters)
        elif pipe_arrangement_type == BHType.SINGLEUTUBE:
            params = ["conductivity", "rho_cp", "inner_diameter", "outer_diameter", "shank_spacing", "roughness"]
            if not all(x in pipe_parameters for x in params):
                raise ValueError(f"pipe_arrangement_type of {pipe_arrangement_type!s} requires these inputs: {params}")
            self.pipe = Pipe.init_single_u_tube(**pipe_parameters)
        elif pipe_arrangement_type == BHType.DOUBLEUTUBESERIES:
            params = ["conductivity", "rho_cp", "inner_diameter", "outer_diameter", "shank_spacing", "roughness"]
            if not all(x in pipe_parameters for x in params):
                raise ValueError(f"pipe_arrangement_type of {pipe_arrangement_type!s} requires these inputs: {params}")
            self.pipe = Pipe.init_double_u_tube_series(**pipe_parameters)
        elif pipe_arrangement_type == BHType.DOUBLEUTUBEPARALLEL:
            params = ["conductivity", "rho_cp", "inner_diameter", "outer_diameter", "shank_spacing", "roughness"]
            if not all(x in pipe_parameters for x in params):
                raise ValueError(f"pipe_arrangement_type of {pipe_arrangement_type!s} requires these inputs: {params}")
            self.pipe = Pipe.init_double_u_tube_parallel(**pipe_parameters)
        else:  # Assuming coaxial
            params = [
                "conductivity_inner",
                "rho_cp",
                "conductivity_outer",
                "inner_pipe_d_in",
                "inner_pipe_d_out",
                "outer_pipe_d_in",
                "outer_pipe_d_out",
            ]
            if not all(x in pipe_parameters for x in params):
                raise ValueError(f"pipe_arrangement_type of {BHType.COAXIAL!s} requires these inputs: {params}")
            pipe_parameters["conductivity"] = (
                pipe_parameters["conductivity_inner"],
                pipe_parameters["conductivity_outer"],
            )
            del pipe_parameters["conductivity_inner"]
            del pipe_parameters["conductivity_outer"]
            self.pipe = Pipe.init_coaxial(**pipe_parameters)
        self.pygfunction_borehole = Borehole(100, borehole_buried_depth, borehole_radius, x=0.0, y=0.0)
        self.bhe_type = pipe_arrangement_type
        if self.is_helical:
            # helical coil lengths are fixed by the external g-function
            self.pygfunction_borehole.H = self.helical_length
        self.ghe_geometry_set = False
        self.design_parameters_set = False
        self.flow_parameters_set = False
        self.geometric_constraint: (
            GeometricConstraintsBiRectangle
            | GeometricConstraintsBiRectangleConstrained
            | GeometricConstraintsNearSquare
            | GeometricConstraintsRectangle
            | GeometricConstraintsRowWise
            | GeometricConstraintsBiZoned
            | None
        ) = None
        self.geom_type: DesignGeomType | None
        self.pre_designed_area: float = 0.0
        self.pre_designed_locations: list[tuple[float, float]] | None = None
        self.pre_designed_height: float = 20.0
        self.current_ghe: GHE | None = None
        self.design: DesignBase | None = None
        self.continue_if_design_unmet: bool = True
        self.min_eft: float = 0.0
        self.max_eft: float = 35.0
        self.max_height: float = 150.0
        self.min_height: float = 20.0
        self.max_boreholes: int = 200
        self.flow_rate: float = 0.0
        self.is_sizable: bool = False

    @property
    def is_helical(self) -> bool:
        return self.bhe_type == BHType.HELICAL

    @property
    def helical_length(self) -> float:
        if self.pipe.helical_g is None:
            raise ValueError("Only helical coils have a fixed g-function length")
        return self.pipe.helical_g.length_m

    @property
    def simulation_method(self) -> TimestepType:
        """Helical coils and time-varying ground temperatures need hourly simulation; otherwise use hybrid."""
        if self.is_helical or self.soil.has_hourly_ugt:
            return TimestepType.HOURLY
        return TimestepType.HYBRID

    @classmethod
    def init_from_dictionary(
        cls,
        ghe_dict: dict,
        fluid_inputs: dict | None = None,
        soil_inputs: dict | None = None,
    ) -> "GroundHeatExchanger":
        """
        Initialize a GroundHeatExchanger object from input dictionaries, performing validation and ultimately calling
        the main object constructor.
        :param ghe_dict: Dictionary of GHE-specific parameters from the ground_heat_exchanger schema field.
        :param fluid_inputs: Optional dictionary of fluid input parameters, see the input schema fluid spec for details.
        :param soil_inputs: Top-level vertical-soil parameters shared by the GHEs in the input file.
        :return: GroundHeatExchanger object.
        # TODO: Add validation back in to the input fields
        """
        grout_parameters: dict = ghe_dict["grout"]
        g_c: float = grout_parameters["thermal_conductivity_w_per_m_k"]
        g_rho_cp: float = grout_parameters["volumetric_heat_capacity_j_per_m3_k"]

        if soil_inputs is None:
            raise ValueError("Top-level soil inputs are required to initialize a ground heat exchanger.")
        soil_parameters = soil_inputs
        s_k: float = soil_parameters["thermal_conductivity_w_per_m_k"]
        s_rho_cp: float = soil_parameters["volumetric_heat_capacity_j_per_m3_k"]
        s_temp: float | None = soil_parameters.get("undisturbed_ground_temperature_c")
        s_temp_hourly: list[float] | None = None
        if "hourly_undisturbed_ground_temperature" in soil_parameters:
            s_temp_hourly = get_hourly_undisturbed_ground_temperature(
                soil_parameters["hourly_undisturbed_ground_temperature"]
            )

        borehole_parameters: dict = ghe_dict["borehole"]
        buried_depth: float = borehole_parameters["top_depth_below_grade_m"]
        diameter: float = borehole_parameters["diameter_m"]
        radius: float = diameter / 2.0

        fluid_dict = (
            fluid_inputs
            if fluid_inputs
            else {
                "fluid_type": "water",
                "concentration_percent": 0.0,
                "property_evaluation_temperature_c": 20.0,
            }
        )
        fluid_name = fluid_dict["fluid_type"]
        concentration_percent = fluid_dict["concentration_percent"]
        temperature = fluid_dict["property_evaluation_temperature_c"]

        pipe_data: dict = ghe_dict["pipe"]
        pipe_type = BHType(pipe_data["arrangement"].replace("_", "").upper())
        pipe_parameters: dict
        if pipe_type == BHType.HELICAL:
            g_spec = pipe_data["g_function"]
            curve = load_helical_g_curve(
                g_spec["file_path"],
                g_spec["coil_active_length_m"],
                s_k / s_rho_cp,
                g_column=g_spec["g_column"],
                log_time_column=g_spec.get("log_time_column"),
                time_seconds_column=g_spec.get("time_seconds_column"),
            )
            pipe_parameters = {
                "effective_borehole_resistance": pipe_data["effective_borehole_thermal_resistance_m_k_per_w"],
                "g_curve": curve,
            }
        elif pipe_type == BHType.COAXIAL:
            pipe_parameters = {
                "rho_cp": pipe_data["volumetric_heat_capacity_j_per_m3_k"],
                "roughness": pipe_data["surface_roughness_m"],
            }
            pipe_parameters.update(
                {
                    "conductivity_inner": pipe_data["inner_pipe_thermal_conductivity_w_per_m_k"],
                    "conductivity_outer": pipe_data["outer_pipe_thermal_conductivity_w_per_m_k"],
                    "inner_pipe_d_in": pipe_data["inner_pipe_inner_diameter_m"],
                    "inner_pipe_d_out": pipe_data["inner_pipe_outer_diameter_m"],
                    "outer_pipe_d_in": pipe_data["outer_pipe_inner_diameter_m"],
                    "outer_pipe_d_out": pipe_data["outer_pipe_outer_diameter_m"],
                }
            )
        else:
            pipe_parameters = {
                "rho_cp": pipe_data["volumetric_heat_capacity_j_per_m3_k"],
                "roughness": pipe_data["surface_roughness_m"],
            }
            pipe_parameters.update(
                {
                    "conductivity": pipe_data["thermal_conductivity_w_per_m_k"],
                    "inner_diameter": pipe_data["inner_diameter_m"],
                    "outer_diameter": pipe_data["outer_diameter_m"],
                    "shank_spacing": pipe_data["shank_spacing_m"],
                }
            )

        ghe: GroundHeatExchanger = cls(
            g_c,
            g_rho_cp,
            s_k,
            s_rho_cp,
            s_temp,
            buried_depth,
            radius,
            pipe_type,
            pipe_parameters,
            fluid_name,
            concentration_percent,
            temperature,
            soil_hourly_undisturbed_temperature=s_temp_hourly,
        )
        return ghe

    def ghe_setup(self, ghe_dict):
        self.configure_ghe_flow(ghe_dict)
        if "fixed_borefield" in ghe_dict:
            self.is_sizable = False
            self.configure_geometry(ghe_dict["fixed_borefield"], is_pre_designed=True)
        else:
            self.is_sizable = True
            self.configure_geometry(ghe_dict["borefield_layout_constraints"], is_pre_designed=False)
            self.configure_design(ghe_dict["design"])

    def configure_geometry(self, geom: dict, is_pre_designed=False):
        if not is_pre_designed:
            geometry_map = {geom.name: geom for geom in DesignGeomType}
            self.geom_type = geometry_map.get(geom["method"].replace("_", "").upper())
            match self.geom_type:
                case DesignGeomType.RECTANGLE:
                    # max_height: float, min_height: float, length: float, width: float, b_min: float, b_max: float
                    self.geometric_constraint = GeometricConstraintsRectangle(
                        length=geom["length_m"],
                        width=geom["width_m"],
                        b_min=geom["minimum_borehole_spacing_m"],
                        b_max=geom["maximum_borehole_spacing_m"],
                    )
                case DesignGeomType.NEARSQUARE:
                    self.geometric_constraint = GeometricConstraintsNearSquare(
                        b=geom["borehole_spacing_m"],
                        length=geom["length_m"],
                    )
                case DesignGeomType.BIRECTANGLE:
                    self.geometric_constraint = GeometricConstraintsBiRectangle(
                        length=geom["length_m"],
                        width=geom["width_m"],
                        b_min=geom["minimum_borehole_spacing_m"],
                        b_max_x=geom["maximum_borehole_spacing_x_m"],
                        b_max_y=geom["maximum_borehole_spacing_y_m"],
                    )
                case DesignGeomType.BIZONEDRECTANGLE:
                    self.geometric_constraint = GeometricConstraintsBiZoned(
                        length=geom["length_m"],
                        width=geom["width_m"],
                        b_min=geom["minimum_borehole_spacing_m"],
                        b_max_x=geom["maximum_borehole_spacing_x_m"],
                        b_max_y=geom["maximum_borehole_spacing_y_m"],
                    )
                case DesignGeomType.BIRECTANGLECONSTRAINED:
                    no_go_boundaries = self._boundary_list_collection(geom.get("no_go_boundary_coordinates_m"))
                    removal_options = self._removal_options(geom.get("borehole_removal_options"))
                    b_max_x = geom.get("maximum_borehole_spacing_x_m")
                    b_max_y = geom.get("maximum_borehole_spacing_y_m")
                    self.geometric_constraint = GeometricConstraintsBiRectangleConstrained(
                        b_min=geom["minimum_borehole_spacing_m"],
                        property_boundary=self._coordinate_lists(geom["property_boundary_coordinates_m"]),
                        b_max_x=b_max_x,
                        b_max_y=b_max_y,
                        no_go_boundaries=no_go_boundaries,
                        borehole_removal_options=removal_options,
                    )
                case DesignGeomType.ROWWISE:
                    # use perimeter calculations if present
                    perimeter_spacing_ratio = geom.get("perimeter_spacing_ratio")
                    spacing_step = geom["borehole_spacing_step_m"]
                    no_go_boundaries = self._boundary_list_collection(geom.get("no_go_boundary_coordinates_m"))
                    self.geometric_constraint = GeometricConstraintsRowWise(
                        perimeter_spacing_ratio=perimeter_spacing_ratio,
                        max_spacing=geom["maximum_borehole_spacing_m"],
                        min_spacing=geom["minimum_borehole_spacing_m"],
                        spacing_step=spacing_step,
                        max_rotation=geom["maximum_rotation_degrees"] * DEG_TO_RAD,
                        min_rotation=geom["minimum_rotation_degrees"] * DEG_TO_RAD,
                        rotate_step=geom["rotation_step_degrees"],
                        property_boundary=self._coordinate_lists(geom["property_boundary_coordinates_m"]),
                        no_go_boundaries=no_go_boundaries,
                    )
                case _:
                    raise ValueError(f'DesignGeomType "{self.geom_type}" not supported')
        else:
            self.pre_designed_height = geom["active_borehole_length_m"]
            if geom["arrangement"] == "manual":
                self.pre_designed_locations = self._coordinates(geom["borehole_coordinates_m"])
                if "borefield_plan_area_m2" in geom:
                    self.pre_designed_area = geom["borefield_plan_area_m2"]
            elif geom["arrangement"] == "rectangle":
                num_bh_x = geom["borehole_count_x"]
                num_bh_y = geom["borehole_count_y"]
                spacing_x = geom["borehole_spacing_x_m"]
                spacing_y = geom["borehole_spacing_y_m"]
                self.pre_designed_locations = rectangle(num_bh_x, num_bh_y, spacing_x, spacing_y)
                self.pre_designed_area = (num_bh_x - 1) * spacing_x * (num_bh_y - 1) * spacing_y
            else:
                raise RuntimeError("Invalid arrangement type for pre_designed borehole field")

        self.ghe_geometry_set = True

    @staticmethod
    def _coordinates(coordinates: list[dict[str, float]]) -> list[tuple[float, float]]:
        return [(coordinate["x"], coordinate["y"]) for coordinate in coordinates]

    @staticmethod
    def _coordinate_lists(coordinates: list[dict[str, float]]) -> list[list[float]]:
        return [[coordinate["x"], coordinate["y"]] for coordinate in coordinates]

    @classmethod
    def _boundary_list_collection(
        cls, boundaries: list[list[dict[str, float]]] | None
    ) -> list[list[list[float]]] | None:
        if boundaries is None:
            return None
        return [cls._coordinate_lists(boundary) for boundary in boundaries]

    @classmethod
    def _removal_options(cls, options: dict | None) -> dict:
        if options is None:
            return {"borehole_removal_method": "RADIAL"}
        internal = {"borehole_removal_method": options["borehole_removal_method"].upper()}
        if "borehole_removal_points_m" in options:
            internal["points"] = cls._coordinates(options["borehole_removal_points_m"])
        if "borehole_removal_line_segments_m" in options:
            internal["line_segments"] = [
                cls._coordinates(segment) for segment in options["borehole_removal_line_segments_m"]
            ]
        return internal

    def configure_design(self, design_parameters):
        # grab some design conditions
        self.continue_if_design_unmet = design_parameters["continue_if_design_unmet"]
        self.min_eft = design_parameters["minimum_entering_fluid_temperature_c"]
        self.max_eft = design_parameters["maximum_entering_fluid_temperature_c"]
        self.max_height = design_parameters["maximum_active_borehole_length_m"]
        self.min_height = design_parameters["minimum_active_borehole_length_m"]
        if self.is_helical:
            # Helical coils are sized by count only, at the length the external g-function was computed for
            length = self.helical_length
            length_tolerance = 1e-6
            if abs(self.min_height - length) > length_tolerance or abs(self.max_height - length) > length_tolerance:
                print(
                    f"Helical coil length is fixed at {length:.4f} m by its g-function; ignoring the design "
                    f"active length range {self.min_height:.4f}-{self.max_height:.4f} m."
                )
            self.min_height = self.max_height = length
        self.max_boreholes = design_parameters.get("maximum_borehole_count")
        end_month = 2
        ghe_loads = []
        match self.geometric_constraint:
            case GeometricConstraintsRectangle():
                # max_height: float, min_height: float, length: float, width: float, b_min: float, b_max: float
                design = DesignRectangle(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsNearSquare():
                design = DesignNearSquare(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiZoned():
                design = DesignBiZoned(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiRectangle():
                design = DesignBiRectangle(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiRectangleConstrained():
                design = DesignBiRectangleConstrained(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsRowWise():
                design = DesignRowWise(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case _:
                raise ValueError(f'DesignGeomType "{self.geom_type}" not supported')
        self.design = design
        self.design_parameters_set = True

    def configure_ghe_flow(self, ghe_dict: dict):
        self.flow_rate = ghe_dict["design_volumetric_flow_rate_per_borehole_l_per_s"]
        self.flow_parameters_set = True

    def retrieve_flow(self, coordinates, rho):
        v_flow_system = self.flow_rate * len(coordinates)
        # Input flow is L/s per borehole; convert to kg/s per borehole.
        m_flow_borehole = self.flow_rate / 1000.0 * rho
        return v_flow_system, m_flow_borehole

    def new_nbh_design(self, design_nbh):
        design_nbh = clip(design_nbh, *self.design.get_bounds())
        new_coords = self.design.closest_nbh(design_nbh)
        self.pre_designed_locations = new_coords
        self.pre_designed_height = self.max_height
        self.initialize_pre_designed_ghe()

    def new_ts_design(self, target_spacing):
        if self.geom_type != DesignGeomType.ROWWISE:
            raise ValueError('"new_ts_design" can only be used on GHEs which have RowWisegeometric constraints.')
        new_coords = self.design.get_field_by_target_spacing(target_spacing)
        self.pre_designed_locations = new_coords
        self.pre_designed_height = self.max_height
        self.initialize_pre_designed_ghe()

    def average_bound_nbh(self):
        return average(self.design.get_bounds())

    def initialize_pre_designed_ghe(
        self, log_time=eskilson_log_times(), start_month=0, end_month=0, hourly_extraction_ground_loads=[]
    ):
        v_flow_system, m_flow_borehole = self.retrieve_flow(self.pre_designed_locations, self.fluid.rho)
        self.log_time = log_time
        self.pygfunction_borehole.H = self.pre_designed_height
        borehole = self.pygfunction_borehole
        fluid = self.fluid
        pipe = self.pipe
        grout = self.grout
        soil = self.soil

        b = borehole_spacing(borehole, self.pre_designed_locations)

        g_function = calc_g_func_for_multiple_lengths(
            b,
            [borehole.H],
            borehole.r_b,
            borehole.D,
            m_flow_borehole,
            self.bhe_type,
            self.log_time,
            self.pre_designed_locations,
            fluid,
            pipe,
            grout,
            soil,
        )

        # Initialize the GHE object
        self.current_ghe = GHE(
            v_flow_system,
            b,
            self.bhe_type,
            fluid,
            borehole,
            pipe,
            grout,
            soil,
            g_function,
            start_month,
            end_month,
            hourly_extraction_ground_loads,
        )

    def simulate_fixed_borefield(
        self, end_month: int, ghe_dict: dict, loads_override: list[float] | None = None
    ) -> tuple[GHE, float]:
        """
        Simulate a fixed (pre-designed) borefield with known loads, without any sizing.

        :param end_month: last month of the simulation; must be a multiple of 12
        :param ghe_dict: GHE input dictionary with "fixed_borefield" and, unless loads_override is given, "loads"
        :param loads_override: optional hourly ground extraction loads (W) to use instead of the GHE's "loads"
        :return: the simulated GHE object and the run time (s)
        """
        if (end_month % MONTHS_IN_YEAR) > 0:
            raise ValueError(f"end_month must be a multiple of {MONTHS_IN_YEAR}")
        if loads_override is not None:
            ghe_loads = loads_override
        elif "loads" in ghe_dict:
            ghe_loads = get_loads(ghe_dict["name"], SimCompType.GROUND_HEAT_EXCHANGER.name, ghe_dict["loads"])
        else:
            raise ValueError('Simulating a fixed borefield requires "loads" or a load override.')

        start_time = time()
        self.configure_ghe_flow(ghe_dict)
        self.configure_geometry(ghe_dict["fixed_borefield"], is_pre_designed=True)
        if self.is_helical:
            self.helical_g_curve_check(self.pre_designed_height)
        self.initialize_pre_designed_ghe(start_month=1, end_month=end_month, hourly_extraction_ground_loads=ghe_loads)
        ghe = cast(GHE, self.current_ghe)
        # Fixed borefields are always simulated hourly: there is no sizing loop to keep fast
        ghe.simulate(TimestepType.HOURLY)
        return ghe, time() - start_time

    def helical_g_curve_check(self, length: float) -> None:
        if self.pipe.helical_g is not None:
            self.pipe.helical_g.check_length(length)

    def design_and_size_ghe(
        self, end_month: int, loads_override: list[float] | None = None, ghe_dict: dict | None = None
    ):
        ghe_loads: list[float]
        if loads_override is not None:
            ghe_loads = loads_override
        elif ghe_dict is not None:
            ghe_loads = get_loads(ghe_dict["name"], SimCompType.GROUND_HEAT_EXCHANGER.name, ghe_dict["loads"])
        else:
            raise ValueError(
                'Either a load override or a "loads" must exist in the GHE dictionary to design/size a GHE.'
            )

        if (end_month % MONTHS_IN_YEAR) > 0:
            raise ValueError(f"end_month must be a multiple of {MONTHS_IN_YEAR}")

        if not self.flow_parameters_set:
            if ghe_dict is not None:
                self.configure_ghe_flow(ghe_dict)
            else:
                raise ValueError("GHE dictionary is required if flow parameters have not been set.")

        # set up the geometry constraints section
        if not self.ghe_geometry_set:
            if ghe_dict is not None:
                self.configure_geometry(ghe_dict["borefield_layout_constraints"])
            else:
                raise ValueError("GHE dictionary is required if geometry constraints have not been set.")

        # Make sure that necessary design conditions are set
        if not self.design_parameters_set:
            if ghe_dict is not None:
                self.configure_design(ghe_dict["design"])
            else:
                raise ValueError("GHE dictionary is required if design parameters have not been set.")

        design: DesignBase
        match self.geometric_constraint:
            case GeometricConstraintsRectangle():
                # max_height: float, min_height: float, length: float, width: float, b_min: float, b_max: float
                design = DesignRectangle(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsNearSquare():
                design = DesignNearSquare(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiZoned():
                design = DesignBiZoned(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiRectangle():
                design = DesignBiRectangle(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsBiRectangleConstrained():
                design = DesignBiRectangleConstrained(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case GeometricConstraintsRowWise():
                design = DesignRowWise(
                    self.flow_rate,
                    self.pygfunction_borehole,
                    self.fluid,
                    self.pipe,
                    self.grout,
                    self.soil,
                    1,
                    end_month,
                    self.max_eft,
                    self.min_eft,
                    self.max_height,
                    self.min_height,
                    self.continue_if_design_unmet,
                    self.max_boreholes,
                    self.geometric_constraint,
                    ghe_loads,
                    method=self.simulation_method,
                )
            case _:
                raise ValueError(f'DesignGeomType "{self.geom_type}" not supported')

        start_time = time()
        search = design.find_design()  # TODO: I wonder if it would simplify things to just return the GHE object
        search_time = time() - start_time
        found_ghe = cast(GHE, search.ghe)
        if self.is_helical:
            # helical coil length is fixed; the search only selects the number of coils, so re-simulate the
            # selected field to leave its results (not the last trial's) on the GHE object
            found_ghe.simulate(self.simulation_method)
        else:
            found_ghe.compute_g_functions(self.min_height, self.max_height)
            found_ghe.size(self.simulation_method, self.max_height, self.min_height, self.max_eft, self.min_eft)
        self.current_ghe = found_ghe
        self.search = search
        self.design = design
        return search, search_time, found_ghe

    def get_design_area(self) -> float:
        if not self.ghe_geometry_set:
            raise ValueError("A set of geometric constraints needs to be set before a design area can be defined.")

        if self.pre_designed_area:
            return self.pre_designed_area

        match self.geometric_constraint:
            case GeometricConstraintsRectangle():
                # max_height: float, min_height: float, length: float, width: float, b_min: float, b_max: float
                area = self.geometric_constraint.length * self.geometric_constraint.width
            case GeometricConstraintsNearSquare():
                area = self.geometric_constraint.length * self.geometric_constraint.length
            case GeometricConstraintsBiZoned():
                area = self.geometric_constraint.length * self.geometric_constraint.width
            case GeometricConstraintsBiRectangle():
                area = self.geometric_constraint.length * self.geometric_constraint.width
            case GeometricConstraintsBiRectangleConstrained():
                area = 0
                for prop_bound in self.geometric_constraint.property_boundary:
                    area += get_area(prop_bound)  # This presumes that property polygons are non-intersecting
                ng = self.geometric_constraint.no_go_boundaries
                if ng is not None:
                    for ng_zone in ng:
                        area -= get_area(ng_zone)  # This presumes that no-go zone polygons are non-intersecting
            case GeometricConstraintsRowWise():
                area = get_area(self.geometric_constraint.property_boundary)
                if self.geometric_constraint.no_go_boundaries is not None:
                    for ng_zone in self.geometric_constraint.no_go_boundaries:
                        area -= get_area(ng_zone)  # This presumes that no-go zone polygons are non-intersecting
            case _:
                raise ValueError(f'DesignGeomType "{self.geom_type}" not supported')
        return area

    def get_design_volume(self):
        area = self.get_design_area()
        if not self.design_parameters_set and self.pre_designed_height is None:
            raise ValueError("Design parameters must be known before the design volume can be determined.")
        elif self.pre_designed_height is not None:
            return area * self.pre_designed_height
        else:
            return area * self.max_height

    def get_g_function(
        self, ghe_dict: (dict | None) = None, boundary_condition="MIFT"
    ) -> tuple[ndarray, ndarray, ndarray]:
        # TODO: Create a SingleUTube class or something in order to get the STS stitched up
        if ghe_dict is not None:
            pre_designed = ghe_dict["fixed_borefield"]
            self.configure_geometry(pre_designed, is_pre_designed=True)
            self.configure_ghe_flow(ghe_dict)
        elif not self.ghe_geometry_set:
            raise ValueError(
                "The field geometry either needs to be set before calling this function or provided in a"
                " GHE dictionary provided."
            )
        if self.pre_designed_locations is None:
            raise ValueError(
                'Pre-designed locations are not already defined ghe_dict must be given to call "get_g_function"'
            )
        if not self.flow_parameters_set:
            raise ValueError(
                "Flow parameters either need to be set before calling this function or provided in a GHE dictionary."
            )

        m_flow_borehole = self.flow_rate * self.fluid.rho / 1000  # L/s per borehole to kg/s

        self.pygfunction_borehole.H = self.pre_designed_height

        if self.is_helical:
            # external single-coil curve plus field interaction; it is already borehole-wall referenced
            g_function = calc_g_func_for_multiple_lengths(
                borehole_spacing(self.pygfunction_borehole, self.pre_designed_locations),
                [self.pre_designed_height],
                self.pygfunction_borehole.r_b,
                self.pygfunction_borehole.D,
                m_flow_borehole,
                self.bhe_type,
                eskilson_log_times(),
                self.pre_designed_locations,
                self.fluid,
                self.pipe,
                self.grout,
                self.soil,
            )
            g_helical = array(next(iter(g_function.g_lts.values())))
            return array(g_function.log_time), g_helical, g_helical.copy()

        ts = self.pre_designed_height**2 / (9 * self.soil.alpha)
        log_time_lts = eskilson_log_times()
        time_values = exp(log_time_lts) * ts

        g_lts = calculate_g_function(
            m_flow_borehole,
            self.pipe.type,
            time_values,
            self.pre_designed_locations,
            self.pygfunction_borehole,
            self.fluid,
            self.pipe,
            self.grout,
            self.soil,
            boundary_condition=boundary_condition,
        )

        single_u_bh = SingleUTube(
            m_flow_borehole, self.fluid, self.pygfunction_borehole, self.pipe, self.grout, self.soil
        )

        log_time_sts, g_sts = single_u_bh.calc_sts_g_functions()
        g_bhw = single_u_bh.g_bhw

        g_interp = combine_sts_lts(
            log_time_lts,
            g_lts.tolist(),
            log_time_sts.tolist(),
            g_sts.tolist(),
        )

        g_bhw_interp = combine_sts_lts(
            log_time_lts,
            g_lts.tolist(),
            log_time_sts.tolist(),
            g_bhw.tolist(),
        )

        log_time_to_write = array(log_time_sts.tolist() + log_time_lts)
        g_to_write = g_interp(log_time_to_write)
        g_bhw_to_write = g_bhw_interp(log_time_to_write)

        return log_time_to_write, g_to_write, g_bhw_to_write

    # def write_input_file(self, output_file_path: Path, simulation_parameters:
    # SimulationParameters) -> None:
    #     """
    #     Writes an input file based on current simulation configuration.
    #
    #     :param output_file_path: output directory to write input file.
    #     :raises AttributeError: If necessary class attributes are not set.
    #     :raises ValueError: If the pipe type is not supported.
    #     """
    #     # TODO: geometric constraints are currently held in two places
    #     #       SimulationParameters and GeometricConstraints
    #     #       these should be consolidated
    #     d_geo = self._geometric_constraints.to_input()
    #     d_geo["max_height"] = simulation_parameters.max_height
    #     d_geo["min_height"] = simulation_parameters.min_height
    #
    #     # TODO: data held in different places
    #     d_des = self._design.to_input()
    #     d_des["max_eft"] = simulation_parameters.max_EFT_allowable
    #     d_des["min_eft"] = simulation_parameters.min_EFT_allowable
    #
    #     if simulation_parameters.max_boreholes is not None:
    #         d_des["max_boreholes"] = simulation_parameters.max_boreholes
    #     if simulation_parameters.continue_if_design_unmet is True:
    #         d_des["continue_if_design_unmet"] = simulation_parameters.continue_if_design_unmet
    #
    #     # pipe data
    #     d_pipe = {"rho_cp": self.pipe.rho_cp, "roughness": self.pipe.roughness}
    #
    #     if self.pipe.type in [BHPipeType.SINGLEUTUBE, BHPipeType.DOUBLEUTUBEPARALLEL, BHPipeType.DOUBLEUTUBESERIES]:
    #         d_pipe["inner_diameter"] = self.pipe.r_in * 2.0
    #         d_pipe["outer_diameter"] = self.pipe.r_out * 2.0
    #         d_pipe["shank_spacing"] = self.pipe.s
    #         d_pipe["conductivity"] = self.pipe.k
    #     elif self.pipe.type == BHPipeType.COAXIAL:
    #         d_pipe["inner_pipe_d_in"] = self.pipe.r_in[0] * 2.0
    #         d_pipe["inner_pipe_d_out"] = self.pipe.r_in[1] * 2.0
    #         d_pipe["outer_pipe_d_in"] = self.pipe.r_out[0] * 2.0
    #         d_pipe["outer_pipe_d_out"] = self.pipe.r_out[1] * 2.0
    #         d_pipe["conductivity_inner"] = self.pipe.k[0]
    #         d_pipe["conductivity_outer"] = self.pipe.k[1]
    #     else:
    #         raise ValueError(f"Invalid pipe type '{self.pipe.type.name if self.pipe.type else 'None'}'")
    #
    #     d_pipe["arrangement"] = self.pipe.type.name
    #
    #     d = {
    #         "fluid": self.fluid.to_input(),
    #         "grout": self.grout.to_input(),
    #         "soil": self.soil.to_input(),
    #         "pipe": d_pipe,
    #         # "borehole": self._borehole.to_input(),
    #         # "simulation": self._simulation_parameters.to_input(),
    #         "geometric_constraints": d_geo,
    #         "design": d_des,
    #         "loads": {"ground_loads": self._ground_loads},
    #     }
    #
    #     output_file_path.parent.mkdir(parents=True, exist_ok=True)
    #     output_file_path.write_text(dumps(d, sort_keys=True, indent=2, separators=(",", ": ")))
