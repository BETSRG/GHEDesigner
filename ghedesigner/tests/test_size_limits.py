from unittest.mock import Mock, patch

import pytest

from ghedesigner.enums import TimestepType
from ghedesigner.ghe.boreholes.core import Borehole
from ghedesigner.ghe.boreholes.radial_short_time_solver import RadialShortTimeSolver
from ghedesigner.ghe.design.birectangle_constrained import DesignBiRectangleConstrained
from ghedesigner.ghe.design.near_square import DesignNearSquare, GeometricConstraintsNearSquare
from ghedesigner.ghe.domains import (
    bi_rectangle_nested,
    bi_rectangle_zoned_nested,
    square_and_near_square,
    square_and_near_square_adjusted_nbh,
)
from ghedesigner.ghe.pipe import Pipe
from ghedesigner.ghe.search.bisection_1d import Bisection1D
from ghedesigner.ghe.search.bisection_2d import Bisection2D
from ghedesigner.ghe.search.bisection_zd import BisectionZD
from ghedesigner.ghe.search.rowwise import RowWiseModifiedBisectionSearch
from ghedesigner.media import Fluid, Grout, Soil
from ghedesigner.tests.test_base_case import GHEBaseTest


class TestFindNearSquareDesign(GHEBaseTest):
    @staticmethod
    def get_pipe() -> Pipe:
        # 1-1/4" in DR-11 HDPE
        return Pipe.init_single_u_tube(
            conductivity=0.4,
            rho_cp=1542000.0,
            inner_diameter=0.03404,
            outer_diameter=0.04216,
            shank_spacing=0.01856,
            roughness=1.0e-6,
        )

    def test_small_loads(self):
        pipe = self.get_pipe()
        fluid = Fluid("water")
        grout = Grout(1.0, 3901000.0)
        soil = Soil(3.493, 2.5797e06, 10.0)
        ground_loads = [1.0e2] * 8760
        borehole = Borehole(burial_depth=2.0, borehole_radius=0.0751)
        geometry = GeometricConstraintsNearSquare(b=6.096, length=20)
        design = DesignNearSquare(
            v_flow=1.0,
            borehole=borehole,
            fluid=fluid,
            pipe=pipe,
            grout=grout,
            soil=soil,
            start_month=1,
            end_month=12,
            max_eft=35,
            min_eft=5,
            max_height=135,
            min_height=60,
            continue_if_design_unmet=True,
            max_boreholes=100,
            geometric_constraints=geometry,
            hourly_extraction_ground_loads=ground_loads,
            method=TimestepType.HYBRID,
        )
        search = design.find_design()
        u_tube_height = search.ghe.bhe.borehole.H
        self.assertAlmostEqual(60, u_tube_height, delta=0.1)
        borehole_location_data_rows = search.ghe.gFunction.bore_locations
        self.assertEqual(1, len(borehole_location_data_rows))

    def test_big_loads(self):
        pipe = self.get_pipe()
        fluid = Fluid("water")
        grout = Grout(1.0, 3901000.0)
        soil = Soil(3.493, 2.5797e06, 10.0)
        ground_loads = [1.0e6] * 8760
        borehole = Borehole(burial_depth=2.0, borehole_radius=0.0751)
        geometry = GeometricConstraintsNearSquare(b=6.096, length=20)
        design = DesignNearSquare(
            v_flow=1.0,
            borehole=borehole,
            fluid=fluid,
            pipe=pipe,
            grout=grout,
            soil=soil,
            start_month=1,
            end_month=240,
            max_eft=35,
            min_eft=5,
            max_height=213,
            min_height=60,
            continue_if_design_unmet=True,
            max_boreholes=100,
            geometric_constraints=geometry,
            hourly_extraction_ground_loads=ground_loads,
            method=TimestepType.HYBRID,
        )
        search = design.find_design()
        u_tube_height = search.ghe.bhe.borehole.H
        self.assertAlmostEqual(213, u_tube_height, delta=0.1)
        borehole_location_data_rows = search.ghe.gFunction.bore_locations
        self.assertEqual(16, len(borehole_location_data_rows))

    def test_big_loads_with_max_boreholes(self):
        pipe = self.get_pipe()
        fluid = Fluid("water")
        grout = Grout(1.0, 3901000.0)
        soil = Soil(3.493, 2.5797e06, 10.0)
        ground_loads = [1.0e6] * 8760
        borehole = Borehole(burial_depth=2.0, borehole_radius=0.0751)
        geometry = GeometricConstraintsNearSquare(b=6.096, length=100)
        design = DesignNearSquare(
            v_flow=1.0,
            borehole=borehole,
            fluid=fluid,
            pipe=pipe,
            grout=grout,
            soil=soil,
            start_month=1,
            end_month=240,
            max_eft=35,
            min_eft=5,
            max_height=213,
            min_height=60,
            continue_if_design_unmet=True,
            max_boreholes=100,
            geometric_constraints=geometry,
            hourly_extraction_ground_loads=ground_loads,
            method=TimestepType.HYBRID,
        )
        search = design.find_design()
        u_tube_height = search.ghe.bhe.borehole.H
        self.assertAlmostEqual(213, u_tube_height, delta=0.1)
        borehole_location_data_rows = search.ghe.gFunction.bore_locations
        # The cap is inclusive, so the 10 x 10 layout is available.
        self.assertEqual(100, len(borehole_location_data_rows))

    def test_big_loads_with_one_borehole_allowed(self):
        geometry = GeometricConstraintsNearSquare(b=6.096, length=100)
        design = DesignNearSquare(
            v_flow=1.0,
            borehole=Borehole(burial_depth=2.0, borehole_radius=0.0751),
            fluid=Fluid("water"),
            pipe=self.get_pipe(),
            grout=Grout(1.0, 3901000.0),
            soil=Soil(3.493, 2.5797e06, 10.0),
            start_month=1,
            end_month=240,
            max_eft=35,
            min_eft=5,
            max_height=213,
            min_height=60,
            continue_if_design_unmet=True,
            max_boreholes=1,
            geometric_constraints=geometry,
            hourly_extraction_ground_loads=[1.0e6] * 8760,
            method=TimestepType.HYBRID,
        )
        self.assertEqual(design.get_bounds(), (1, 1))
        search = design.find_design()
        self.assertEqual(1, len(search.ghe.gFunction.bore_locations))

    def test_constrained_bounds_respect_the_borehole_cap(self):
        design = object.__new__(DesignBiRectangleConstrained)
        design.min_nbh, design.max_nbh = 2, 40
        for cap, bounds in ((None, (2, 40)), (25, (2, 25)), (60, (2, 40))):
            design.max_boreholes = cap
            self.assertEqual(design.get_bounds(), bounds)

    def test_search_reports_a_cap_below_every_layout(self):
        search = object.__new__(Bisection1D)
        search.coordinates_domain = [[(0.0, 0.0)] * count for count in (4, 6, 9)]
        search.max_boreholes = 3
        with pytest.raises(ValueError, match=r"at most maximum_borehole_count 3 boreholes\. The smallest has 4\."):
            search.search()

    def _deferred_search(self, borehole, max_height, search_type=Bisection1D):
        if search_type is RowWiseModifiedBisectionSearch:
            layout = {"geometric_constraints": None}
        else:
            layout = {"coordinates_domain": [[(0.0, 0.0)]], "field_descriptors": ["1X1"]}
        return search_type(
            **layout,
            v_flow=1.0,
            borehole=borehole,
            fluid=Fluid("water"),
            pipe=self.get_pipe(),
            grout=Grout(1.0, 3901000.0),
            soil=Soil(3.493, 2.5797e06, 10.0),
            max_boreholes=1,
            min_height=60,
            max_height=max_height,
            continue_if_design_unmet=True,
            start_month=1,
            end_month=12,
            min_eft=5,
            max_eft=35,
            hourly_extraction_ground_loads=[100.0] * 8760,
            method=TimestepType.HYBRID,
            search=False,
        )

    def test_deferred_searches_keep_independent_trial_lengths(self):
        source = Borehole(borehole_height=135.0, burial_depth=2.0, borehole_radius=0.0751)
        short = self._deferred_search(source, 100)
        long = self._deferred_search(source, 200)
        rowwise = self._deferred_search(source, 200, RowWiseModifiedBisectionSearch)

        self.assertEqual(short.ghe.bhe.borehole.H, 100)
        self.assertEqual(long.ghe.bhe.borehole.H, 135)
        self.assertEqual(source.H, 135)
        rowwise.initialize_ghe([(0.0, 0.0)], 60)
        self.assertEqual(rowwise.ghe.bhe.borehole.H, 60)
        self.assertEqual(source.H, 135)

    def test_bisection_trial_reuses_sts_at_the_same_height(self):
        coordinates = [(0.0, 0.0)]
        search = self._deferred_search(Borehole(borehole_height=135.0, burial_depth=2.0, borehole_radius=0.0751), 100)
        with patch.object(
            RadialShortTimeSolver, "solve", autospec=True, side_effect=RadialShortTimeSolver.solve
        ) as solve:
            # A deferred search exposes its first field on demand, within the design limits.
            initial = search.ghe
            self.assertEqual(search.max_height, initial.bhe.borehole.H)
            assert search.ghe is initial
            solve.assert_called_once()
            solve.reset_mock()

            search.calculate_excess(coordinates, 100.0)
            solve.assert_called_once()
            field = search.ghe
            assert field is not initial
            field.compute_g_functions(60.0, 100.0)
            initial_temperatures = field.simulate(search.method)
            solve.assert_called_once()

            field.bhe.borehole.H = 60.0
            assert field.simulate(search.method) != initial_temperatures
            assert initial.bhe.borehole.H == 100.0
            assert solve.call_count == 2
            field.bhe.borehole.H = 100.0
            assert field.simulate(search.method) == initial_temperatures
            assert solve.call_count == 3


def test_near_square_limits_both_axes_to_the_property():
    fields, labels = square_and_near_square(1, 3, 5)
    assert labels == ["1X1", "1X2", "2X2", "2X3", "3X3"]
    assert all(max(x, y) <= 10 for field in fields for x, y in field)
    with pytest.raises(ValueError, match="Desired NBH"):
        square_and_near_square_adjusted_nbh(1, 3, 5, 10)


def _fake_search_init(self, coordinates_domain, field_descriptors, *args, **_kwargs) -> None:
    """Set up a search without computing g-functions."""
    self.max_boreholes, self.min_height, self.max_height, self.continue_if_design_unmet = args[6:10]
    self.coordinates_domain = coordinates_domain
    self.fieldDescriptors = field_descriptors
    self.min_eft, self.max_eft = 5.0, 35.0
    self.disp = False
    self.max_iter = 15
    self.calculated_temperatures = {}
    self.at_maximum_size = self.at_minimum_size = False
    self.searchTracker = []
    self.ghe = Mock()
    self.ghe.bhe.borehole.H = self.max_height


def _fake_excess(self, coordinates, _height, field_specifier="N/A") -> float:
    # Five boreholes meet both temperature limits at any length.
    self.searchTracker.append([field_specifier, len(coordinates)])
    return 4.5 - len(coordinates)


def _fake_initialize(self, coordinates, _height, field_specifier="N/A") -> None:
    self.chosen = (coordinates, field_specifier)


@pytest.mark.parametrize(
    ("search_type", "domain_builder"),
    [(Bisection2D, bi_rectangle_nested), (BisectionZD, bi_rectangle_zoned_nested)],
)
def test_nested_searches_keep_small_layouts_under_the_borehole_cap(search_type, domain_builder) -> None:
    # Every nested domain's largest layout exceeds the cap, but each also holds small layouts within it.
    nested, descriptors = domain_builder(100, 100, 2, 10, 12)
    assert all(len(domain[-1]) > 50 for domain in nested)
    with (
        patch.object(Bisection1D, "__init__", _fake_search_init),
        patch.object(Bisection1D, "calculate_excess", _fake_excess),
        patch.object(Bisection1D, "initialize_ghe", _fake_initialize),
    ):
        search = search_type(
            nested,
            descriptors,
            1.0,
            None,
            None,
            None,
            None,
            None,
            50,
            60,
            135,
            False,
            1,
            12,
            5,
            35,
            [],
            TimestepType.HYBRID,
        )

    assert 5 <= len(search.selected_coordinates) <= 50
    assert all(count <= 50 for _, count in search.searchTracker)


@pytest.mark.parametrize("search_type", [Bisection2D, BisectionZD])
def test_nested_search_returns_first_layout_that_exactly_meets_limit(search_type) -> None:
    nested = [[[(0, 0)], [(0, 0), (1, 0)]], [[(0, 0), (0, 1)], [(0, 0), (0, 1), (1, 0)]]]

    def excess(_self, coordinates, height, field_specifier="N/A"):  # noqa: ARG001
        return (135 - height) - (len(coordinates) - 1)

    with (
        patch.object(Bisection1D, "__init__", _fake_search_init),
        patch.object(Bisection1D, "calculate_excess", excess),
        patch.object(Bisection1D, "initialize_ghe", _fake_initialize),
    ):
        search = search_type(
            nested,
            [["first", "second"], ["other", "last"]],
            1,
            None,
            None,
            None,
            None,
            None,
            3,
            60,
            135,
            False,
            1,
            12,
            5,
            35,
            [],
            TimestepType.HYBRID,
        )
    assert search.chosen == (nested[0][0], "first")
    assert search.at_minimum_size


@pytest.mark.parametrize(("step", "limit"), [(0, 5), (1e-20, 5), (10, 9.25), (0, 10)])
def test_rowwise_keeps_feasible_layout_and_label_within_spacing_bounds(step, limit):
    search = Mock()
    search.geometricConstraints = Mock(min_spacing=5, max_spacing=10, spacing_step=step, perimeter_spacing_ratio=0)
    search.max_iter = 1
    search.advanced_tracking = []
    evaluated = []

    def layout(spacing, *_args, **_kwargs):
        evaluated.append(spacing)
        return [(0, 0), (spacing, 0)], f"spacing {spacing:g}"

    def excess(field, *_args, **_kwargs):
        return field[1][0] - limit if len(field) == 2 else 10

    search.calculate_excess.side_effect = excess
    search.ghe.bhe.borehole.H = 100

    # A wider feasible spacing wins the secondary search on total drilling.
    def set_height(field, *_args, **_kwargs):
        search.ghe.bhe.borehole.H = 100 - field[1][0]

    search.initialize_ghe.side_effect = set_height
    with (
        patch("ghedesigner.ghe.search.rowwise.gen_shape", return_value=(None, None)),
        patch("ghedesigner.ghe.search.rowwise.field_optimization_fr", side_effect=layout),
    ):
        field, label = RowWiseModifiedBisectionSearch.search(search)

    assert max(evaluated) <= 10
    assert field[1][0] <= limit
    assert label == f"spacing {field[1][0]:g}"
