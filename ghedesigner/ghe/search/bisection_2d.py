from pygfunction.boreholes import Borehole

from ghedesigner.enums import TimestepType
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.ghe.search.bisection_1d import Bisection1D, cap_nested_domain
from ghedesigner.media import Fluid, Grout, Soil


class Bisection2D(Bisection1D):
    def __init__(
        self,
        coordinates_domain_nested: list,
        field_descriptors: list,
        v_flow: float,
        borehole: Borehole,
        fluid: Fluid,
        pipe: Pipe,
        grout: Grout,
        soil: Soil,
        max_boreholes: int | None,
        min_height: float,
        max_height: float,
        continue_if_design_unmet: bool,
        start_month: int,
        end_month: int,
        min_eft: float,
        max_eft: float,
        hourly_extraction_ground_loads: list,
        method: TimestepType,
        max_iter=15,
        disp=False,
        field_type="N/A",
        load_years=None,
    ) -> None:
        if load_years is None:
            load_years = [2019]
        if disp:
            print("Note: This routine requires a nested bisection search.")
        coordinates_domain_nested, field_descriptors = cap_nested_domain(
            coordinates_domain_nested, field_descriptors, max_boreholes
        )
        self.load_years = load_years
        # Get a coordinates domain for initialization
        coordinates_domain = coordinates_domain_nested[0]
        super().__init__(
            coordinates_domain,
            field_descriptors[0],
            v_flow,
            borehole,
            fluid,
            pipe,
            grout,
            soil,
            max_boreholes,
            min_height,
            max_height,
            continue_if_design_unmet,
            start_month,
            end_month,
            min_eft,
            max_eft,
            hourly_extraction_ground_loads,
            method=method,
            max_iter=max_iter,
            disp=disp,
            search=False,
            field_type=field_type,
            load_years=load_years,
        )

        # TODO why is the class variable set to an empty list and not the `coordinates_domain_nested` argument?
        # self.coordinates_domain_nested = []
        self.calculated_temperatures_nested = []
        # Tack on one borehole at the beginning to provide a high excess temperature
        outer_domain = [coordinates_domain_nested[0][0]]
        outer_descriptors = [field_descriptors[0][0]]
        for cdn, fd in zip(coordinates_domain_nested, field_descriptors, strict=True):
            outer_domain.append(cdn[-1])
            outer_descriptors.append(fd[-1])

        self.coordinates_domain = outer_domain
        # Label the outer layouts, which the first nested domain's descriptors may be too few to cover.
        self.fieldDescriptors = outer_descriptors

        outer_selection_key, _ = self.search()

        self.calculated_temperatures_nested.append(self.calculated_temperatures)

        # Index zero represents the first layout of the first group.
        group = max(0, outer_selection_key - 1)
        self.coordinates_domain = coordinates_domain_nested[group]
        self.fieldDescriptors = field_descriptors[group]

        # Reset calculated temperatures
        self.calculated_temperatures = {}

        self.selection_key, self.selected_coordinates = self.search()
        self.at_minimum_size = group == 0 and self.selection_key == 0
        self.at_maximum_size = (
            group == len(coordinates_domain_nested) - 1 and self.selection_key == len(self.coordinates_domain) - 1
        )
