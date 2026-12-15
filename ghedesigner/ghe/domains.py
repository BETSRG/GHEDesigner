from math import ceil, floor, inf, isfinite, sqrt
from typing import cast

from ghedesigner.ghe.coordinates import (
    c_shape,
    general_field_nbh_adjustment,
    l_shape,
    lop_u,
    rectangle,
    rectangle_adjusted_nbh,
    transpose_coordinates,
    zoned_rectangle,
)
from ghedesigner.ghe.shape import point_polygon_check

DEFAULT_MINIMUM_BOREHOLE_SPACING = 5.0


def determine_largest_rectangle(property_boundary: list[list[list[float]]]):
    x_max = -inf
    y_max = -inf
    x_min = inf
    y_min = inf
    for bf_outline in property_boundary:
        for x, y in bf_outline:
            x_max = max(x, x_max)
            y_max = max(y, y_max)
            x_min = min(x, x_min)
            y_min = min(y, y_min)

    return [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max], [x_min, y_min]]


def remove_cutout(coordinates, boundaries, remove_inside=True, keep_contour=True, on_edge_tolerance=0.01):
    if isinstance(boundaries[0][0], (int, float)):
        boundaries = [boundaries]

    new_coordinates = []
    inside = 1
    on_edge = 0
    for coordinate in coordinates:
        boundary_results = []
        for boundary in boundaries:
            boundary_results.append(point_polygon_check(boundary, coordinate, on_edge_tolerance=on_edge_tolerance))
        if remove_inside:
            if (inside not in boundary_results) and not (on_edge in boundary_results and not keep_contour):
                new_coordinates.append(coordinate)
        elif (inside in boundary_results) or (on_edge in boundary_results and keep_contour):
            new_coordinates.append(coordinate)

    return new_coordinates


def split_by_property_boundary(original_domain, boundaries, on_edge_tolerance=0.01):
    if isinstance(boundaries[0][0], (int, float)):
        boundaries = [boundaries]

    number_of_boundaries = len(boundaries)
    split_domain = []
    for coordinates in original_domain:
        inside = 1
        on_edge = 0
        split_coordinates = [[] for _ in range(number_of_boundaries)]
        for coordinate in coordinates:
            for b_dx, boundary in enumerate(boundaries):
                boundary_results = []
                for bound in boundary:
                    boundary_results.append(point_polygon_check(bound, coordinate, on_edge_tolerance=on_edge_tolerance))
                if inside in boundary_results or on_edge in boundary_results:
                    split_coordinates[b_dx].append(coordinate)
                    break
        split_domain.append(split_coordinates)
    return split_domain


def square_and_near_square(lower: int, upper: int, b: float):
    if lower < 1 or upper < 1:
        raise ValueError("The lower and upper arguments must be positive integer values.")
    if upper < lower:
        raise ValueError("The lower argument should be less than or equal to the upper.")

    field_descriptors = []
    coordinates_domain = []
    # field_descriptors = ["1X1", "1X2", "1X3"]
    # coordinates_domain = [
    #     [[0, 0]],
    #     [[0, 0], [0, b]],
    #     [[0, 0], [0, b], [0, 2 * b]]
    # ]

    for i in range(lower, upper + 1):
        for j in range(i, min(i + 1, upper) + 1):
            coordinates = rectangle(i, j, b, b)

            coordinates_domain.append(coordinates)
            field_descriptors.append(f"{i}X{j}")

    return coordinates_domain, field_descriptors


def square_and_near_square_adjusted_nbh(lower: int, upper: int, b: float, desired_nbh):
    if lower < 1 or upper < 1:
        raise ValueError("The lower and upper arguments must be positive integer values.")
    if upper < lower:
        raise ValueError("The lower argument should be less than or equal to the upper.")
    if desired_nbh > upper**2 or desired_nbh < lower * lower:
        raise ValueError("Desired NBH is not possible with the upper and lower bounds.")
    smaller_side_length = sqrt(desired_nbh)
    if smaller_side_length % 1.0 == 0:
        smaller_side_length = int(smaller_side_length)
        return rectangle(smaller_side_length, smaller_side_length, b, b)
    else:
        smaller_side_length = int(smaller_side_length)
        larger_side_length = smaller_side_length + 1
        if smaller_side_length * larger_side_length == desired_nbh:
            return rectangle(smaller_side_length, larger_side_length, b, b)
        elif smaller_side_length * larger_side_length > desired_nbh:
            return rectangle_adjusted_nbh(smaller_side_length, larger_side_length, b, b, desired_nbh)
        else:
            return rectangle_adjusted_nbh(larger_side_length, larger_side_length, b, b, desired_nbh)


def general_domain_nbh_adjustment(field_domain, field_sizes, min_nbh, max_nbh, desired_nbh, removal_options):
    if desired_nbh < min_nbh:
        return general_field_nbh_adjustment(field_domain[0], desired_nbh, removal_options)
    elif desired_nbh > max_nbh:
        raise ValueError("Requested field size exceeds what exists within the field domain.")
    else:
        x_l = 0
        x_r = len(field_domain) - 1
        if field_sizes[x_l] == desired_nbh:
            return field_domain[x_l]
        if field_sizes[x_r] == desired_nbh:
            return field_domain[x_r]
        while True:
            x_m = int(0.5 * (x_l + x_r))
            if field_sizes[x_m] == desired_nbh:
                return field_domain[x_m]
            if x_m in (x_l, x_r):
                break
            if field_sizes[x_m] < desired_nbh:
                x_l = x_m
            else:
                x_r = x_m
        print(f"Removing {field_sizes[x_r] - desired_nbh} boreholes.")
        return general_field_nbh_adjustment(field_domain[x_r], desired_nbh, removal_options)


def rectangular_borehole_counts(length: float, b_min: float, b_max: float, minimum_count: int = 2) -> tuple[int, int]:
    """Return the borehole counts that can span one property axis within the spacing limits."""
    upper = length / b_min + 1
    if not isfinite(upper):
        raise ValueError("The property length and minimum borehole spacing give an unrepresentable borehole count.")
    first, last = max(minimum_count, ceil(length / b_max + 1)), floor(upper)
    if first > last:
        raise ValueError(
            f"No rectangular layout can span {length:g} m with spacing from {b_min:g} to {b_max:g} m "
            f"and at least {minimum_count} boreholes along that axis."
        )
    return first, last


def rectangular(length_x: float, length_y: float, b_min: float, b_max: float, disp: bool = False):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
        transpose = False
    else:
        length_1 = length_y
        length_2 = length_x
        transpose = True

    rectangle_domain = []
    field_descriptors = []
    n_min, n_max = rectangular_borehole_counts(length_1, b_min, b_max)

    n_2_old = 1

    if disp:
        print(50 * "-")
        print("Rectangular Domain\nNx\tNy\tBx\tBy")

    _iter = 0

    for num_borehole in range(n_min, n_max + 1):
        # Check to see if we bracket
        b = length_1 / (num_borehole - 1)
        n_2 = floor((length_2 / b) + 1)

        if _iter == 0:
            for i in range(1, n_min):
                r = rectangle(i, 1, b, b)
                if transpose:
                    r = transpose_coordinates(r)
                rectangle_domain.append(r)
                field_descriptors.append(f"{i}X{1}_B{b:0.2f}")
            for j in range(1, n_2):
                r = rectangle(n_min, j, b, b)
                if transpose:
                    r = transpose_coordinates(r)
                rectangle_domain.append(r)
                field_descriptors.append(f"{n_min}X{j}_B{b:0.2f}")

            _iter += 1
        if n_2_old == n_2:
            pass
        else:
            r = rectangle(num_borehole, n_2, b, b)
            if disp:
                print(f"{num_borehole}\t{n_2}\t{b}\t{b}")
            if transpose:
                r = transpose_coordinates(r)
            rectangle_domain.append(r)
            field_descriptors.append(f"{num_borehole}X{n_2}_B{b:0.2f}")
            n_2_old = n_2

        num_borehole += 1  # noqa: PLW2901

    return rectangle_domain, field_descriptors


def bi_rectangular(length_x, length_y, b_min, b_max_x, b_max_y, transpose=False, disp=False):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
        b_max_1 = b_max_x
        b_max_2 = b_max_y
    else:
        length_1 = length_y
        length_2 = length_x
        b_max_1 = b_max_y
        b_max_2 = b_max_x
        transpose = True

    bi_rectangle_domain = []
    field_descriptors = []
    # if it is the first case in the domain, we want to step up from one
    # borehole, to a line, to adding the rows
    _iter = 0

    n_min, n_max = rectangular_borehole_counts(length_1, b_min, b_max_1)
    n_2 = ceil((length_2 / b_max_2) + 1)
    b_2 = length_2 / (n_2 - 1)
    for n_1 in range(n_min, n_max + 1):
        b_1 = length_1 / (n_1 - 1)

        if _iter == 0:
            for i in range(1, n_1):
                coordinates = rectangle(i, 1, b_1, b_2)
                if transpose:
                    coordinates = transpose_coordinates(coordinates)
                bi_rectangle_domain.append(coordinates)
                field_descriptors.append(f"{i}X{1}_B1{b_1:0.2f}_B2{b_2:0.2f}")
            for j in range(1, n_2):
                coordinates = rectangle(n_1, j, b_1, b_2)
                if transpose:
                    coordinates = transpose_coordinates(coordinates)
                bi_rectangle_domain.append(coordinates)
                field_descriptors.append(f"{n_1}X{j}_B1{b_1:0.2f}_B2{b_2:0.2f}")

            _iter += 1

        if disp:
            print(f"{n_1}x{n_2} with {b_1:0.1f}x{b_2:0.1f}")

        coordinates = rectangle(n_1, n_2, b_1, b_2)
        if transpose:
            coordinates = transpose_coordinates(coordinates)
        bi_rectangle_domain.append(coordinates)
        field_descriptors.append(f"{n_1}X{n_2}_B1{b_1:0.2f}_B2{b_2:0.2f}")

        n_1 += 1  # noqa: PLW2901

    return bi_rectangle_domain, field_descriptors


def bi_rectangle_nested(length_x, length_y, b_min, b_max_x, b_max_y, disp=False):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
        b_max_1 = b_max_x
        b_max_2 = b_max_y
        transpose = False
    else:
        length_1 = length_y
        length_2 = length_x
        b_max_1 = b_max_y
        b_max_2 = b_max_x
        transpose = True

    n_min, n_max = rectangular_borehole_counts(length_2, b_min, b_max_2)

    bi_rectangle_nested_domain = []
    field_descriptors = []

    for n_2 in range(n_min, n_max + 1):
        b_2 = length_2 / (n_2 - 1)
        bi_rectangle_domain, f_d = bi_rectangular(
            length_1, length_2, b_min, b_max_1, b_2, transpose=transpose, disp=disp
        )
        # print("Bi-Rectangular: ",bi_rectangle_domain)
        bi_rectangle_nested_domain.append(bi_rectangle_domain)
        # fieldDescriptors.append(
        #     str(length_1) + "X" + str(length_2) + "_" + str(B_min) + "_" + str(B_max_1)+"_"+str(b_2)
        # )
        field_descriptors.append(f_d)

    return bi_rectangle_nested_domain, field_descriptors


def zoned_rectangle_domain(length_x, length_y, n_x, n_y, transpose=False):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
        n_1 = n_x
        n_2 = n_y
    else:
        length_1 = length_y
        length_2 = length_x
        n_1 = n_y
        n_2 = n_x

    b_1 = length_1 / (n_1 - 1)
    b_2 = length_2 / (n_2 - 1)

    _zoned_rectangle_domain = []
    field_descriptors = []

    n_i1 = 1
    n_i2 = 1

    z = zoned_rectangle(n_1, n_2, b_1, b_2, n_i1, n_i2)
    _zoned_rectangle_domain.append(z)
    field_descriptors.append(f"{n_1}X{n_2}_{n_i1}X{n_i2}_B1{b_1:0.2f}_B2{b_2:0.2f}")

    while n_i1 < (n_1 - 2) or n_i2 < (n_2 - 2):
        ratio = b_1 / b_2

        # general case where we can reduce in either direction
        # inner rectangular spacing
        bi_1 = (n_1 - 1) * b_1 / (n_i1 + 1)
        # bi_2 = (n_2 - 1) * b_2 / (n_i2 + 1)
        # inner spacings for increasing each row
        # bi_1_p1 = (n_1 - 1) * b_1 / (n_i1 + 2)
        bi_2_p1 = (n_2 - 1) * b_2 / (n_i2 + 2)

        ratio_1 = bi_1 / bi_2_p1
        # ratio_2 = bi_2 / bi_1_p1

        # we only want to increase one at a time, and we want to increase
        # the one that will keep the inner rectangle furthest from the perimeter

        if ratio_1 > ratio:
            n_i1 += 1
        elif ratio_1 <= ratio:
            n_i2 += 1
        else:
            raise ValueError(
                "This function should not have ever made it to this point, there may be a problem with the inputs."
            )
        z = zoned_rectangle(n_1, n_2, b_1, b_2, n_i1, n_i2)
        if transpose:
            z = transpose_coordinates(z)
        _zoned_rectangle_domain.append(z)
        field_descriptors.append(f"{n_1}X{n_2}_{n_i1}X{n_i2}_B1{b_1:0.2f}_B2{b_2:0.2f}")

    return _zoned_rectangle_domain, field_descriptors


def bi_rectangle_zoned_nested(length_x, length_y, b_min, b_max_x, b_max_y):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
        b_max_1 = b_max_x
        b_max_2 = b_max_y
        transpose = False
    else:
        length_1 = length_y
        length_2 = length_x
        b_max_1 = b_max_y
        b_max_2 = b_max_x
        transpose = True

    # A zoned rectangle needs an interior row and column in addition to its perimeter.
    n_min_1, n_max_1 = rectangular_borehole_counts(length_1, b_min, b_max_1, 3)
    n_min_2, n_max_2 = rectangular_borehole_counts(length_2, b_min, b_max_2, 3)

    bi_rectangle_zoned_nested_domain = []
    field_descriptors = []

    n_1_values = list(range(n_min_1, n_max_1 + 1))
    n_2_values = list(range(n_min_2, n_max_2 + 1))

    j = 0  # pertains to n_1_values
    k = 0  # pertains to n_2_values
    index_l = 0

    domain = []
    f_d = []
    for i in range(len(n_1_values) + len(n_2_values) - 1):
        if index_l == 0:
            b_x = length_x / (n_min_1 - 1)
            b_y = length_y / (n_min_2 - 1)

            # go from one borehole to a line
            for index_l in range(1, n_min_1 + 1):
                r = rectangle(index_l, 1, b_x, b_y)
                if transpose:
                    r = transpose_coordinates(r)
                domain.append(r)
                f_d.append(f"{index_l}X{1}_{b_x:0.2f}X{b_y:0.2f}")

            # go from a line to an L
            for index_l in range(2, n_min_2 + 1):
                l_shape_object = l_shape(n_min_1, index_l, b_x, b_y)
                if transpose:
                    l_shape_object = transpose_coordinates(l_shape_object)
                domain.append(l_shape_object)
                f_d.append(f"{n_min_1}X{index_l}_{b_x:0.2f}X{b_y:0.2f}")

            # go from an L to a U
            for index_l in range(2, n_min_2 + 1):
                lop_u_field = lop_u(n_min_1, n_min_2, b_x, b_y, index_l)
                if transpose:
                    lop_u_field = transpose_coordinates(lop_u_field)
                domain.append(lop_u_field)
                f_d.append(f"{n_min_1}X{n_min_2}_{b_x:0.2f}X{b_y:0.2f}")

            # go from a U to an open
            for index_l in range(1, n_min_1 - 1):
                c = c_shape(n_min_1, n_min_2, b_x, b_y, index_l)
                if transpose:
                    c = transpose_coordinates(c)
                domain.append(c)
                f_d.append(f"{n_min_1}X{n_min_2}_{b_x:0.2f}X{b_y:0.2f}")

            index_l += 1

        if i % 2 == 0:
            bi_rectangle_zoned_domain, f_ds = zoned_rectangle_domain(
                length_1, length_2, n_1_values[j], n_2_values[k], transpose=transpose
            )
            domain.extend(bi_rectangle_zoned_domain)
            f_d.extend(f_ds)
            if j < len(n_1_values) - 1:
                j += 1
            else:
                k += 1
        else:
            bi_rectangle_zoned_domain, f_ds = zoned_rectangle_domain(
                length_1, length_2, n_1_values[j], n_2_values[k], transpose=transpose
            )
            domain.extend(bi_rectangle_zoned_domain)
            f_d.extend(f_ds)
            if k < len(n_2_values) - 1:
                k += 1
            else:
                j += 1

    bi_rectangle_zoned_nested_domain.append(domain)
    field_descriptors.append(f_d)

    return bi_rectangle_zoned_nested_domain, field_descriptors


def polygonal_land_constraint(
    b_min: float,
    b_max_x: float,
    b_max_y: float,
    property_boundary: list[list[list[float]]],
    no_go_boundaries: list[list[list[float]]] | None = None,
    keep_contour: tuple[bool, bool] | None = None,
):
    if no_go_boundaries is None:
        no_go_boundaries = []
    if keep_contour is None:
        keep_contour = cast(tuple[bool, bool], (True, False))

    outer_rectangle = determine_largest_rectangle(property_boundary)

    x, y = list(zip(*outer_rectangle))
    length = max(x)
    width = max(y)
    coordinates_domain_nested, field_descriptors = bi_rectangle_nested(length, width, b_min, b_max_x, b_max_y)

    coordinates_domain_nested_cutout = []
    field_descriptors_cutout = []

    for i, domain in enumerate(coordinates_domain_nested):
        new_coordinates_domain = []
        new_field_descriptors = []
        included_lengths = []
        for j, coordinates in enumerate(domain):
            # Remove boreholes outside of property
            new_coordinates = remove_cutout(
                coordinates, property_boundary, remove_inside=False, keep_contour=keep_contour[0]
            )
            if len(new_coordinates) == 0:
                continue
            # Remove boreholes inside of building
            if len(no_go_boundaries) > 0:
                new_coordinates = remove_cutout(
                    new_coordinates, no_go_boundaries, remove_inside=True, keep_contour=keep_contour[1]
                )
            new_coord_length = len(new_coordinates)
            if len(new_coordinates) == 0 or new_coord_length in included_lengths:
                continue
            included_lengths.append(new_coord_length)
            new_coordinates_domain.append(new_coordinates)
            new_field_descriptors.append(field_descriptors[i][j])
        coordinates_domain_nested_cutout.append(new_coordinates_domain)
        field_descriptors_cutout.append(new_field_descriptors)

    coordinates_domain_nested_cutout_reordered = []
    field_descriptors_reordered = []
    for idx, domain in enumerate(coordinates_domain_nested_cutout):
        domain_reordered, f_d_reordered = reorder_domain(domain, field_descriptors_cutout[idx])
        coordinates_domain_nested_cutout_reordered.append(domain_reordered)
        field_descriptors_reordered.append(f_d_reordered)

    return coordinates_domain_nested_cutout_reordered, field_descriptors_reordered


def bi_rectangle_close_spacing(length_x, length_y, b_min, transpose=False, disp=False):
    # Make this work for the transpose
    if length_x >= length_y:
        length_1 = length_x
        length_2 = length_y
    else:
        length_1 = length_y
        length_2 = length_x
        transpose = True

    bi_rectangle_domain = []
    field_descriptors = []
    # find the maximum number of boreholes as a float
    n_1_max = (length_1 / b_min) + 1
    n_1_min = 1

    # if it is the first case in the domain, we want to step up from one
    # borehole, to a line, to adding the rows
    _iter = 0

    n_min = ceil(n_1_min)
    n_max = floor(n_1_max)
    previous_n2_max = 0
    for n_1 in range(n_min, n_max + 1):
        b_1 = length_1 / (n_1 - 1) if n_1 > 1 else DEFAULT_MINIMUM_BOREHOLE_SPACING
        n_2_max = floor(length_2 / b_1) + 1 if n_1 > 1 else 1
        n2_set = [n_2_max] if n_2_max == previous_n2_max else [n_2_max - 1, n_2_max]
        previous_n2_max = n_2_max
        for n_2 in n2_set:
            b_2 = length_2 / (n_2 - 1) if n_2 > 1 else DEFAULT_MINIMUM_BOREHOLE_SPACING

            if _iter == 0:
                for i in range(1, n_1):
                    coordinates = rectangle(i, 1, b_1, b_1)
                    if transpose:
                        coordinates = transpose_coordinates(coordinates)
                    bi_rectangle_domain.append(coordinates)
                    field_descriptors.append(f"{i}X{1}_B1{b_1:0.2f}_B2{b_1:0.2f}")
                for j in range(1, n_2):
                    b_j = length_2 / (j - 1) if j > 1 else DEFAULT_MINIMUM_BOREHOLE_SPACING
                    coordinates = rectangle(n_1, j, b_1, b_j)
                    if transpose:
                        coordinates = transpose_coordinates(coordinates)
                    bi_rectangle_domain.append(coordinates)
                    field_descriptors.append(f"{n_1}X{j}_B1{b_1:0.2f}_B2{b_j:0.2f}")

                _iter += 1

            if disp:
                print(f"{n_1}x{n_2} with {b_1:0.1f}x{b_2:0.1f}")

            coordinates = rectangle(n_1, n_2, b_1, b_2)
            if transpose:
                coordinates = transpose_coordinates(coordinates)
            bi_rectangle_domain.append(coordinates)
            field_descriptors.append(f"{n_1}X{n_2}_B1{b_1:0.2f}_B2{b_2:0.2f}")
    return bi_rectangle_domain, field_descriptors


def polygonal_land_constraint_multi_field(
    b_min: float,
    property_boundary: list[list[list[list[float]]]],
    no_go_boundaries: list[list[list[float]]] | None = None,
    keep_contour: tuple[bool, bool] | None = None,
    on_edge_tolerance=0.01,
    split_domains_by_property=True,
):
    if no_go_boundaries is None:
        no_go_boundaries = []
    if keep_contour is None:
        keep_contour = cast(tuple[bool, bool], (True, True))

    flattened_property_boundary = [prop_bound for prop_bounds in property_boundary for prop_bound in prop_bounds]
    outer_rectangle = determine_largest_rectangle(flattened_property_boundary)

    x, y = list(zip(*outer_rectangle))
    length = max(x) - min(x)
    width = max(y) - min(y)
    coordinates_domain, field_descriptors = bi_rectangle_close_spacing(length, width, b_min)
    coordinates_domain = [[(c[0] + min(x), c[1] + min(y)) for c in cd] for cd in coordinates_domain]

    coordinates_domain_cutout = []
    field_descriptors_cutout = []

    coord_lengths = []
    for i, coordinates in enumerate(coordinates_domain):
        # Remove boreholes outside of property
        new_coordinates = remove_cutout(
            coordinates,
            flattened_property_boundary,
            remove_inside=False,
            keep_contour=keep_contour[0],
            on_edge_tolerance=on_edge_tolerance,
        )
        if len(new_coordinates) == 0:
            continue
        # Remove boreholes inside of building
        if len(no_go_boundaries) > 0:
            new_coordinates = remove_cutout(
                new_coordinates,
                no_go_boundaries,
                remove_inside=True,
                keep_contour=keep_contour[1],
                on_edge_tolerance=on_edge_tolerance,
            )
        if len(new_coordinates) == 0 or len(new_coordinates) in coord_lengths:
            continue
        coord_lengths.append(len(new_coordinates))
        coordinates_domain_cutout.append(new_coordinates)
        field_descriptors_cutout.append(field_descriptors[i])

    coordinates_domain_cutout_reordered, field_descriptors_reordered = reorder_domain(
        coordinates_domain_cutout, field_descriptors_cutout
    )

    if not split_domains_by_property:
        return coordinates_domain_cutout_reordered, field_descriptors_reordered
    individual_property_coordinates_domain = split_by_property_boundary(
        coordinates_domain_cutout_reordered, property_boundary, on_edge_tolerance=on_edge_tolerance
    )

    return individual_property_coordinates_domain, field_descriptors_reordered


def reorder_domain(domain, descriptors):
    """
    Sort domains by length. Rearrange descriptors accordingly.
    Solution from: https://stackoverflow.com/a/9764364

    # TODO: Investigate whether this is needed.
    # TODO: Domains may already be presorted by the nature of the preceding algorithms.
    """

    return zip(*sorted(zip(domain, descriptors), key=lambda x: len(x[0])))
