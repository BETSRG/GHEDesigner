from math import isfinite

from ghedesigner.enums import SimCompType
from ghedesigner.utilities import get_building_loads, get_combined_load_source, get_loads


def validate_fixed_cop(building_name: str, source_key: str, cop: float) -> None:
    if not isfinite(cop) or cop <= 0:
        raise ValueError(
            f"Building '{building_name}' requires a finite, positive heat_pump_cop in {source_key} (got {cop})."
        )
    if source_key in ("heating_load_source", "total_load_source") and cop < 1:
        raise ValueError(
            f"Building '{building_name}' requires heat_pump_cop of at least 1 in {source_key} (got {cop})."
        )


def get_standalone_cop(building_name: str, source_key: str, source: dict) -> float:
    cop = source.get("heat_pump_cop")
    if cop is None:
        raise ValueError(f"Building '{building_name}' requires heat_pump_cop in {source_key} for standalone sizing.")
    validate_fixed_cop(building_name, source_key, cop)
    return cop


class HeatPumpFixedCOP:
    def __init__(self, name: str, data: dict) -> None:
        self.name = name
        self.comp_type = SimCompType.HEAT_PUMP
        self.cop: float | None = None
        source = get_combined_load_source(name, data)
        if source is not None:
            self.cop = get_standalone_cop(name, "total_load_source", source)
            self.loads = get_loads(name, self.comp_type.name, source)
            return

        self.mode_cops = {
            mode: get_standalone_cop(name, key, data[key])
            for mode, key in (("heating", "heating_load_source"), ("cooling", "cooling_load_source"))
            if key in data
        }
        self.heating_loads, self.cooling_loads = get_building_loads(name, data)
        if self.heating_loads.size != self.cooling_loads.size:
            raise ValueError(f"Heating and cooling loads for building '{name}' must have the same number of hours.")

    def convert_bldg_load_to_ground_load(self, bldg_load: float) -> float:
        """Return ground heat extraction in watts for a signed building load (positive for heating)."""
        if bldg_load == 0:
            return 0.0
        mode = "heating" if bldg_load > 0 else "cooling"
        cop = self.cop if self.cop is not None else self.mode_cops[mode]
        ground_load_ratio = 1 - 1 / cop if bldg_load > 0 else 1 + 1 / cop
        return bldg_load * ground_load_ratio

    def get_ground_loads(self) -> list[float]:
        if self.cop is not None:
            return list(map(self.convert_bldg_load_to_ground_load, self.loads))
        # Simultaneous heating and cooling each consume compressor power.
        return [
            self.convert_bldg_load_to_ground_load(heating) + self.convert_bldg_load_to_ground_load(-cooling)
            for heating, cooling in zip(self.heating_loads, self.cooling_loads, strict=True)
        ]
