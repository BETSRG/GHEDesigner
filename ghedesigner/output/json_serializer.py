from datetime import datetime
from typing import Any

from ghedesigner.enums import TimestepType
from ghedesigner.ghe.boreholes.base import BoreholeHeatExchanger
from ghedesigner.ghe.boreholes.coaxial_borehole import CoaxialPipe
from ghedesigner.ghe.ground_heat_exchangers import GHE
from ghedesigner.output.converters import hours_to_month, monthly_temperature_summary


def unit(v: float, u: str) -> dict[str, float | str]:
    return {"value": v, "units": u}


class JsonSerializer:
    """Generate the JSON-serializable SimulationSummary object."""

    @staticmethod
    def system_properties(ghe: GHE, *, equivalent: bool = False) -> dict[str, Any]:
        """Describe the physical borefield or its equivalent single-U-tube model for IDF export."""
        bhe = ghe.bhe.to_single() if equivalent else ghe.bhe
        # pipe geometry + reynolds
        if isinstance(bhe.pipe.r_out, float):
            pipe_geometry = {
                "pipe_outer_diameter": unit(bhe.pipe.r_out * 2.0, "m"),
                "pipe_inner_diameter": unit(bhe.pipe.r_in * 2.0, "m"),
            }
            reynolds = BoreholeHeatExchanger.compute_reynolds(bhe.u_tube_mass_flow_rate(), bhe.pipe.r_in, bhe.fluid)
        else:
            pipe_geometry = {
                "inner_pipe_inner_diameter": unit(bhe.pipe.r_in[0] * 2.0, "m"),
                "inner_pipe_outer_diameter": unit(bhe.pipe.r_in[1] * 2.0, "m"),
                "outer_pipe_inner_diameter": unit(bhe.pipe.r_out[0] * 2.0, "m"),
                "outer_pipe_outer_diameter": unit(bhe.pipe.r_out[1] * 2.0, "m"),
            }
            reynolds = CoaxialPipe.compute_reynolds_concentric(
                bhe.m_flow_borehole,
                bhe.r_in_out,
                bhe.r_out_in,
                bhe.fluid,
            )

        return {
            "active_borehole_length": unit(bhe.borehole.H, "m"),
            "g_function_reference_ratio": ghe.bhe.borehole.r_b / ghe.bhe.borehole.H,
            "borehole_diameter": unit(bhe.borehole.r_b * 2.0, "m"),
            "borehole_buried_depth": unit(bhe.borehole.D, "m"),
            "borehole_spacing": unit(ghe.b_spacing, "m"),
            "total_drilling": unit(bhe.borehole.H * len(ghe.gFunction.bore_locations), "m"),
            "field_type": ghe.field_type,
            "field_specifier": ghe.fieldSpecifier,
            "number_of_boreholes": len(ghe.gFunction.bore_locations),
            "shank_spacing": unit(bhe.pipe.s, "m"),
            "pipe_geometry": pipe_geometry,
            "pipe_roughness": unit(bhe.pipe.roughness, "m"),
            "pipe_thermal_conductivity": unit(bhe.pipe.k, "W/m-K"),
            "pipe_volumetric_heat_capacity": unit(bhe.pipe.rho_cp / 1000, "kJ/m3-K"),
            "grout_thermal_conductivity": unit(bhe.grout.k, "W/m-K"),
            "grout_volumetric_heat_capacity": unit(bhe.grout.rho_cp / 1000, "kJ/m3-K"),
            "reynolds_number": reynolds,
            "effective_borehole_resistance": unit(bhe.calc_effective_borehole_resistance(), "m-K/W"),
            "soil_thermal_conductivity": unit(bhe.soil.k, "W/m-K"),
            "soil_volumetric_heat_capacity": unit(bhe.soil.rho_cp / 1000, "kJ/m3-K"),
            "soil_undisturbed_ground_temp": unit(bhe.soil.ugt, "C"),
            "fluid_volumetric_heat_capacity": unit(bhe.fluid.rho_cp / 1000, "kJ/m3-K"),
            "fluid_thermal_conductivity": unit(bhe.fluid.k, "W/m-K"),
            "fluid_viscosity": unit(bhe.fluid.mu, "Pa-s"),
            "fluid_mixture": bhe.fluid.name,
            "fluid_density": unit(bhe.fluid.rho, "kg/m3"),
            "fluid_mass_flow_rate_per_borehole": unit(bhe.m_flow_borehole, "kg/s"),
        }

    @staticmethod
    def summary_object(
        ghe: GHE,
        search_tracker: Any,
        time_sec: float,
        project_name: str,
        notes: str,
        author: str,
        model_name: str,
        load_method: TimestepType,
    ) -> dict[str, Any]:
        # gFunction LTS
        g_lts = ghe.gFunction.g_lts
        titles = ["ln(t/ts)"] + [f"H: {h:0.2f} m" for h in g_lts] + [f"H: {ghe.bhe.borehole.H:0.2f} m"]
        data = []
        ghe_gf = ghe.gFunction.g_function_interpolation(ghe.b_spacing / ghe.bhe.borehole.H)[0]
        for i, t in enumerate(ghe.gFunction.log_time):
            row = [t] + [g_lts[h][i] for h in g_lts] + [ghe_gf[i]]
            data.append(row)

        obj: dict[str, Any] = {
            "project_name": project_name,
            "notes": notes,
            "model_name": model_name,
            "simulation_time_stamp": datetime.now().strftime("%m/%d/%Y %I:%M:%S %p"),
            "simulation_author": author,
            "simulation_runtime": unit(time_sec, "s"),
            "design_selection_search_log": {
                "titles": ["Field", "Excess Temperature", "Max Temperature", "Min Temperature"],
                "units": [" ", "(C)", "(C)", "(C)"],
                "data": search_tracker,
            },
            "ghe_system": {
                "search_log": {"titles": titles, "units": None, "data": data},
                **JsonSerializer.system_properties(ghe),
            },
            "simulation_parameters": {
                "simulation_load_method": load_method.name,
            },
            "simulation_results": {},
            # Every summary records the single U-tube model for IDF export, so older summaries are recognizable.
            "idf_system": JsonSerializer.system_properties(ghe, equivalent=True),
        }

        # Optional convection coefficient
        if hasattr(ghe.bhe, "h_f"):
            obj["ghe_system"]["fluid_convection_coefficient"] = unit(ghe.bhe.h_f, "W/m2-K")

        # Monthly loads (when hybrid loads are provided)
        if getattr(ghe, "hybrid_load", None):
            monthly_load_values: list[list[Any]] = []
            n_months = len(ghe.hybrid_load.monthly_cl) - 1
            n_years = int(n_months / 12)
            months = n_years * [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ]
            for i in range(1, n_months + 1):
                monthly_load_values.append(
                    [
                        months[i - 1],
                        ghe.hybrid_load.monthly_hl[i],
                        ghe.hybrid_load.monthly_cl[i],
                        ghe.hybrid_load.monthly_peak_hl[i],
                        ghe.hybrid_load.monthly_peak_hl_duration[i],
                        ghe.hybrid_load.monthly_peak_cl[i],
                        ghe.hybrid_load.monthly_peak_cl_duration[i],
                    ]
                )
            obj["ghe_system"]["glhe_monthly_loads"] = {
                "titles": [
                    "Month",
                    "Total Heating",
                    "Total Cooling",
                    "Peak Heating",
                    "PH Duration",
                    "Peak Cooling",
                    "PC Duration",
                ],
                "units": ["", "kWh", "kWh", "kW", "hr", "kW", "hr"],
                "data": monthly_load_values,
            }

            # Peak EFTs + monthly temperature summary
            out_array = monthly_temperature_summary(ghe.times, ghe.dTb, ghe.hp_eft, ghe.bhe.soil.ugt)

            max_eft = max(ghe.hp_eft)
            min_eft = min(ghe.hp_eft)
            max_eft_time = hours_to_month(ghe.times[ghe.hp_eft.index(max_eft)])
            min_eft_time = hours_to_month(ghe.times[ghe.hp_eft.index(min_eft)])

            obj["simulation_results"] = {
                "max_hp_eft": unit(max_eft, "C"),
                "max_hp_eft_time": unit(max_eft_time, "months"),
                "min_hp_eft": unit(min_eft, "C"),
                "min_hp_eft_time": unit(min_eft_time, "months"),
                "monthly_temp_summary": {
                    "titles": ["Time", "BH Wall Temp", "Max HP EFT", "Min HP EFT"],
                    "units": ["(months)", "(C)", "(C)", "(C)"],
                    "data": out_array,
                },
            }

        return obj
