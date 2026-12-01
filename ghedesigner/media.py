from collections.abc import Sequence

import numpy as np
from scp import get_fluid
from scp.base_fluid import BaseFluid

from ghedesigner.constants import HOURS_IN_YEAR
from ghedesigner.enums import FluidType


class Fluid:
    def __init__(self, fluid_name: str, temperature: float = 20, percent: float = 0) -> None:
        self.fluid_type = self.get_fluid_type(fluid_name)
        pygfunction_names = {
            FluidType.ETHYLALCOHOL: "ETHYLALCOHOL",
            FluidType.ETHYLENEGLYCOL: "ETHYLENEGLYCOL",
            FluidType.METHYLALCOHOL: "METHYLALCOHOL",
            FluidType.PROPYLENEGLYCOL: "PROPYLENEGLYCOL",
            FluidType.WATER: "WATER",
        }
        self.name = pygfunction_names[self.fluid_type]
        self.temperature = temperature
        self.concentration_percent = percent

        fluid_keys = {
            FluidType.ETHYLALCOHOL: "ethyl_alcohol",
            FluidType.ETHYLENEGLYCOL: "ethylene_glycol",
            FluidType.METHYLALCOHOL: "methyl_alcohol",
            FluidType.PROPYLENEGLYCOL: "propylene_glycol",
            FluidType.WATER: "water",
        }
        fluid_key = fluid_keys[self.fluid_type]
        concentration_frac = self.concentration_percent / 100
        if self.fluid_type == FluidType.WATER:
            self._fluid = get_fluid(fluid_key)
        else:
            self._fluid = get_fluid(fluid_key, concentration=concentration_frac)

        # supported props
        self.cp: float = 0.0
        self.k: float = 0.0
        self.mu: float = 0.0
        self.rho: float = 0.0
        self.rho_cp: float = 0.0
        self.update_props_with_new_temp(temperature)

    @property
    def scp_fluid(self) -> BaseFluid:
        return self._fluid

    @staticmethod
    def get_fluid_type(fluid_name: str) -> FluidType:
        fluid_name_upper = fluid_name.replace("_", " ").upper()
        if fluid_name_upper in ["MEA", "ETHYLALCOHOL", "ETHYL ALCOHOL"]:
            return FluidType.ETHYLALCOHOL
        if fluid_name_upper in ["MEG", "ETHYLENEGLYCOL", "ETHYLENE GLYCOL"]:
            return FluidType.ETHYLENEGLYCOL
        if fluid_name_upper in ["MMA", "METHYLALCOHOL", "METHYL ALCOHOL"]:
            return FluidType.METHYLALCOHOL
        if fluid_name_upper in ["MPG", "PROPYLENEGLYCOL", "PROPYLENE GLYCOL"]:
            return FluidType.PROPYLENEGLYCOL
        if fluid_name_upper == "WATER":
            return FluidType.WATER

        raise ValueError(f'Unsupported fluid type "{fluid_name}"')

    def update_props_with_new_temp(self, temperature: float) -> None:
        self.temperature = temperature
        self.cp = self._fluid.cp(self.temperature)
        self.k = self._fluid.k(self.temperature)
        self.mu = self._fluid.mu(self.temperature)
        self.rho = self._fluid.rho(self.temperature)
        self.rho_cp = self.rho * self.cp


class ThermalProperty:
    def __init__(self, k, rho_cp: float) -> None:
        self.k = k  # Thermal conductivity (W/m.K)
        self.rho_cp = rho_cp  # Volumetric heat capacity (J/K.m3)

    def as_dict(self) -> dict:
        output = {
            "type": str(self.__class__),
            "thermal_conductivity": {"value": self.k, "units": "W/m-K"},
            "volumetric_heat_capacity": {"value": self.rho_cp, "units": "J/K-m3"},
        }
        return output

    def to_input(self) -> dict:
        return {
            "thermal_conductivity_w_per_m_k": self.k,
            "volumetric_heat_capacity_j_per_m3_k": self.rho_cp,
        }


class Grout(ThermalProperty):
    pass


class Soil(ThermalProperty):
    def __init__(
        self,
        k: float,
        rho_cp: float,
        ugt: float | None = None,
        ugt_hourly: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """
        :param k: soil thermal conductivity (W/m-K)
        :param rho_cp: soil volumetric heat capacity (J/m3-K)
        :param ugt: constant undisturbed ground temperature (C). If omitted, the mean of ugt_hourly is used.
        :param ugt_hourly: optional one-year (8760 values) hourly undisturbed ground temperature (C), starting at
            hour 1 of the year. The series repeats every year of the simulation.
        """
        # Make variables from ThermalProperty available to Pipe
        super().__init__(k, rho_cp)

        # Soil specific parameters
        self.ugt_hourly: np.ndarray | None = None
        if ugt_hourly is not None:
            values = np.asarray(ugt_hourly, dtype=float)
            if values.ndim != 1 or values.size != HOURS_IN_YEAR:
                raise ValueError(
                    f"Hourly undisturbed ground temperature must have exactly {HOURS_IN_YEAR} values, got {values.size}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError("Hourly undisturbed ground temperature values must all be finite")
            self.ugt_hourly = values

        if ugt is None:
            if self.ugt_hourly is None:
                raise ValueError("Either a constant or an hourly undisturbed ground temperature is required")
            ugt = float(np.mean(self.ugt_hourly))
        # Representative constant value; used for property evaluation, heat pump curves, and reporting
        self.ugt = ugt
        self.alpha = k / rho_cp

    @property
    def has_hourly_ugt(self) -> bool:
        return self.ugt_hourly is not None

    def ugt_at_hours(self, hours: Sequence[float] | np.ndarray) -> np.ndarray:
        """
        Undisturbed ground temperature at the given simulation hours.

        Hours are 1-based, i.e. hour 1 is the first hour of the year. When an hourly profile is defined it is
        repeated every 8760 hours; otherwise the constant value is returned.
        """
        hours_arr = np.asarray(hours, dtype=float)
        if self.ugt_hourly is None:
            return np.full(hours_arr.shape, self.ugt, dtype=float)
        idx = (np.ceil(hours_arr).astype(np.int64) - 1) % HOURS_IN_YEAR
        return self.ugt_hourly[idx]

    def as_dict(self) -> dict:
        output = super().as_dict()
        output["undisturbed_ground_temperature"] = {"value": self.ugt, "units": "C"}
        if self.ugt_hourly is not None:
            output["undisturbed_ground_temperature_profile"] = "hourly (8760 values, repeated annually)"
        return output

    def to_input(self) -> dict:
        return {
            "thermal_conductivity_w_per_m_k": self.k,
            "volumetric_heat_capacity_j_per_m3_k": self.rho_cp,
            "undisturbed_ground_temperature_c": self.ugt,
        }
