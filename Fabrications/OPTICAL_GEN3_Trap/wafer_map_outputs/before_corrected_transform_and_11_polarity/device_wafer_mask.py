"""Prepare the mirrored, clockwise-rotated device and its mask polarities."""

from pathlib import Path
import hashlib
import json
import os

import klayout.db as kdb


INVERTED_LAYERS = ((8, 0), (10, 0), (11, 0))
UNIT_CELL_NAME = "DEVICE_WAFER_UNIT"


def _single_hole_tiles(box, holes):
    """Partition at gaps between hole bounds, avoiding cuts through curved edges.

    GDS has no native polygon holes. Resolving many circular holes in one giant
    polygon can round bridge intersections by 1 nm. These non-overlapping tiles
    contain at most one hole apiece, so each bridge terminates on a rectangle.
    """
    holes = [p for p in holes if p.bbox().overlaps(box)]
    if len(holes) <= 1:
        clipped = kdb.Region(box)
        if holes:
            clipped -= kdb.Region(holes[0])
        return [clipped]
    candidates = []
    for axis in (0, 1):
        intervals = sorted((p.bbox().left, p.bbox().right) if axis == 0
                           else (p.bbox().bottom, p.bbox().top) for p in holes)
        end = intervals[0][1]
        for start, stop in intervals[1:]:
            if start > end:
                cut = (end + start) // 2
                count = sum((p.bbox().right if axis == 0 else p.bbox().top) <= cut for p in holes)
                candidates.append((max(count, len(holes) - count), -(start - end), axis, cut))
            end = max(end, stop)
    if not candidates:
        raise ValueError("Cannot separate inversion holes without crossing their outlines.")
    _, _, axis, cut = min(candidates)
    if axis == 0:
        a, b = kdb.Box(box.left, box.bottom, cut, box.top), kdb.Box(cut, box.bottom, box.right, box.top)
    else:
        a, b = kdb.Box(box.left, box.bottom, box.right, cut), kdb.Box(box.left, cut, box.right, box.top)
    return _single_hole_tiles(a, holes) + _single_hole_tiles(b, holes)


def _via_layer_complement(original, domain):
    pieces = kdb.Region()
    for p in (original - domain).each():
        pieces.insert(p)
    for rectangle in domain.each():
        if not rectangle.is_box():
            raise ValueError("The inversion boundary must be rectangular.")
        for tile in _single_hole_tiles(rectangle.bbox(), list(original.merged().each())):
            for p in tile.each():
                pieces.insert(p)
    return pieces


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    if path.exists():
        old = path.read_bytes()
        backup = path.with_name(f"{path.stem}_before_{hashlib.sha256(old).hexdigest()[:12]}{path.suffix}")
        if backup.exists() and backup.read_bytes() != old:
            raise ValueError(f"Conflicting backup: {backup}")
        if not backup.exists():
            backup.write_bytes(old)
    pending = path.with_name(path.name + ".pending")
    pending.write_bytes(data)
    os.replace(pending, path)


def prepare_wafer_unit(component, output_path, footprint_um,
                       inversion_domain="unit_cell", die_bounds_um=None,
                       source_via_region=None, source_via_count=None,
                       layer3_x_overhang_um=0.04):
    """Mirror left/right, rotate 90 degrees clockwise, then invert selected layers.

    All operations use the original integer database grid. The source component
    is read only. The result is centered on the original device footprint center;
    no scaling or clipping is performed. Only the outer 3/0 border may exceed
    the nominal X footprint by the explicitly allowed 40 nm per side.
    For four-die inversion, geometry outside
    the four interiors is retained with its original polarity.
    """
    output_path = Path(output_path)
    dbu = component.kcl.dbu
    source = {}
    for index in component.kcl.layout.layer_indices():
        info = component.kcl.layout.get_info(index)
        # Keep untouched-layer polygons separate. Merging fine waveguides into
        # very long polygons can introduce grid slivers when GDS fractures them.
        region = kdb.Region(component.begin_shapes_rec(index))
        if not region.is_empty():
            source[info.layer, info.datatype] = region
    if not source:
        raise ValueError("The device component is empty.")
    boxes = [region.bbox() for region in source.values()]
    bounds = kdb.Box(min(b.left for b in boxes), min(b.bottom for b in boxes),
                     max(b.right for b in boxes), max(b.top for b in boxes))
    if (bounds.left + bounds.right) % 2 or (bounds.bottom + bounds.top) % 2:
        raise ValueError("The source center must lie on the database grid.")
    center = bounds.center()
    center_source = kdb.Trans(-center.x, -center.y)
    mirror_left_right = kdb.Trans(2, True, 0, 0)
    rotate_clockwise = kdb.Trans(3, False, 0, 0)
    transform = rotate_clockwise * mirror_left_right * center_source
    # Independent asymmetric landmark check: (dx, dy) becomes (dy, dx).
    probe = kdb.Point(center.x + 1000, center.y + 2000)
    if transform * probe != kdb.Point(2000, 1000):
        raise ValueError("Unexpected mirror/rotation order.")

    dimensions = [round(float(v) / dbu) for v in footprint_um]
    if len(dimensions) != 2 or min(dimensions) <= 0 or any(v % 2 for v in dimensions):
        raise ValueError("Footprint dimensions must be positive and centered on the database grid.")
    footprint = kdb.Box(-dimensions[0] // 2, -dimensions[1] // 2,
                         dimensions[0] // 2, dimensions[1] // 2)
    footprint_region = kdb.Region(footprint)
    overhang_dbu = round(layer3_x_overhang_um / dbu)
    if overhang_dbu < 0:
        raise ValueError("The border overhang must be nonnegative.")
    border_envelope = kdb.Region(kdb.Box(footprint.left - overhang_dbu, footprint.bottom,
                                        footprint.right + overhang_dbu, footprint.top))
    if inversion_domain == "unit_cell":
        domain = footprint_region.dup()
    elif inversion_domain == "die_interiors":
        if die_bounds_um is None or len(die_bounds_um) != 4:
            raise ValueError("Four original die bounds are required for die-interior inversion.")
        domain = kdb.Region()
        for die in die_bounds_um:
            domain |= kdb.Region(kdb.DBox(*die).to_itype(dbu)).transformed(transform)
        domain = domain.merged()
    else:
        raise ValueError("Inversion domain must be 'unit_cell' or 'die_interiors'.")
    if not (domain - footprint_region).is_empty():
        raise ValueError("The inversion domain exceeds the unit-cell footprint.")

    layout = kdb.Layout()
    layout.dbu = dbu
    cell = layout.create_cell(UNIT_CELL_NAME)
    transformed, final, areas = {}, {}, {}
    for layer, original in sorted(source.items()):
        rotated = original.transformed(transform)
        allowed = border_envelope if layer == (3, 0) else footprint_region
        if not (rotated - allowed).is_empty():
            raise ValueError(f"Layer {layer} exceeds its allowed footprint; geometry was not clipped.")
        if layer == (11, 0):
            result = _via_layer_complement(rotated, domain)
        elif layer in INVERTED_LAYERS:
            result = ((rotated - domain) | (domain - rotated)).merged()
        else:
            result = rotated
        if layer in INVERTED_LAYERS:
            if not ((rotated ^ result) ^ domain).is_empty():
                raise ValueError(f"Incorrect polarity inversion on layer {layer}.")
        elif not (rotated ^ result).is_empty():
            raise ValueError(f"Unexpected change to layer {layer}.")
        cell.shapes(layout.layer(*layer)).insert(result)
        transformed[layer], final[layer] = rotated, result
        areas[f"{layer[0]}/{layer[1]}"] = {
            "source_um2": original.merged().area() * dbu**2,
            "output_um2": result.merged().area() * dbu**2,
            "inverted": layer in INVERTED_LAYERS,
        }
    if source_via_region is not None:
        moved_vias = source_via_region.transformed(transform).merged()
        if not (moved_vias - domain).is_empty():
            raise ValueError("Some ground VIAs lie outside the inversion domain.")
        if not (moved_vias & final[11, 0]).is_empty():
            raise ValueError("The original positive VIAs must become clear holes on inverted 11/0.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".verify.gds")
    layout.write(str(temporary))
    readback = kdb.Layout()
    readback.read(str(temporary))
    if len(readback.top_cells()) != 1:
        raise ValueError("Unit-cell GDS must have exactly one top cell.")
    for layer, expected in final.items():
        actual = kdb.Region(readback.top_cell().begin_shapes_rec(readback.layer(*layer))).merged()
        if not (actual ^ expected).is_empty():
            raise ValueError(f"GDS readback changed layer {layer}.")
    same_geometry = False
    if output_path.exists():
        previous = kdb.Layout()
        previous.read(str(output_path))
        if (len(previous.top_cells()) == 1 and previous.top_cell().name == UNIT_CELL_NAME
                and abs(previous.dbu - dbu) < 1e-12
                and {(i.layer, i.datatype) for i in previous.layer_infos()} == set(final)):
            same_geometry = all((kdb.Region(previous.top_cell().begin_shapes_rec(
                previous.layer(*layer))).merged() ^ expected).is_empty()
                                for layer, expected in final.items())
    if not same_geometry:
        _atomic_bytes(output_path, temporary.read_bytes())
    temporary.unlink()
    report = {
        "cell_name": UNIT_CELL_NAME,
        "source_center_um": [center.x * dbu, center.y * dbu],
        "source_bounds_um": [bounds.left * dbu, bounds.bottom * dbu,
                              bounds.right * dbu, bounds.top * dbu],
        "source_size_um": [bounds.width() * dbu, bounds.height() * dbu],
        "footprint_um": [dimensions[0] * dbu, dimensions[1] * dbu],
        "dbu_um": dbu,
        "layer3_x_overhang_um": overhang_dbu * dbu,
        "transform_order": ["mirror left-right about device center", "rotate 90 degrees clockwise", "center at (0,0)"],
        "coordinate_rule": "x_out = y_source - center_y; y_out = x_source - center_x",
        "inversion_domain": inversion_domain,
        "inverted_layers": [list(layer) for layer in INVERTED_LAYERS],
        "source_via_count": source_via_count,
        "layers": areas,
        "gds_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    _atomic_bytes(output_path.with_suffix(".json"), (json.dumps(report, indent=2) + "\n").encode())
    return layout, cell, report


def plot_unit_layers(gds_path, footprint_um, layers=((1, 0), (3, 0), (8, 0), (10, 0), (11, 0))):
    """Preview the actual exported unit-cell masks, including polygon holes."""
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch, Rectangle

    layout = kdb.Layout()
    layout.read(str(gds_path))
    fig, axes = plt.subplots(1, len(layers), figsize=(15, 7), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        region = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*layer))).merged()
        for polygon in region.each():
            vertices, codes = [], []
            rings = [list(polygon.each_point_hull())]
            rings += [list(polygon.each_point_hole(h)) for h in range(polygon.holes())]
            for points in rings:
                vertices.extend((p.x * layout.dbu / 1000, p.y * layout.dbu / 1000) for p in points)
                vertices.append((points[0].x * layout.dbu / 1000, points[0].y * layout.dbu / 1000))
                codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 1) + [PlotPath.CLOSEPOLY])
            ax.add_patch(PathPatch(PlotPath(vertices, codes), facecolor="#365f91", edgecolor="none"))
        width, height = [v / 1000 for v in footprint_um]
        ax.add_patch(Rectangle((-width / 2, -height / 2), width, height,
                               fill=False, edgecolor="#333333", linewidth=0.6))
        ax.set(xlim=(-width / 2 - .1, width / 2 + .1), ylim=(-height / 2 - .1, height / 2 + .1),
               aspect="equal", xlabel="X (mm)", title=f"{layer[0]}/{layer[1]}" + (" inverted" if layer in INVERTED_LAYERS else ""))
    axes[0, 0].set_ylabel("Y (mm)")
    fig.suptitle("Device unit cell: left-right mirror, then 90° clockwise rotation")
    fig.tight_layout()
    return fig, axes
