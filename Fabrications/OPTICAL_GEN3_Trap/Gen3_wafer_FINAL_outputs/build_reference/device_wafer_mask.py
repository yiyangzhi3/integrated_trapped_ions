"""Rotate the device clockwise, then mirror left/right and set mask polarities."""

from pathlib import Path
import hashlib
import json
import math
import os

import klayout.db as kdb


INVERTED_LAYERS = ((8, 0), (10, 0))
UNIT_CELL_NAME = "DEVICE_WAFER_UNIT"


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
                       layer3_x_overhang_um=0.04,
                       global11_outline_source=None, outline_half_width_um=2.5):
    """Rotate 90 degrees clockwise, mirror left/right, then invert 8/0 and 10/0.

    All operations use the original integer database grid. The source component
    is read only. The result is centered on the original device footprint center;
    no scaling or clipping is performed. Only the outer 3/0 border may exceed
    the nominal X footprint by the explicitly allowed 40 nm per side.
    Layer 8/0 includes the chip borders and streets when using unit-cell
    inversion. Layer 10/0 is inverted only within the four die interiors,
    so no chip-border or street geometry is generated on that layer.
    Optionally add a centered outline band on final 10/0 around the selected
    global-beam 11/0 openings: outset(half width) minus inset(half width).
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
    transform = mirror_left_right * rotate_clockwise * center_source
    # Independent asymmetric landmark check: (dx, dy) becomes (-dy, -dx).
    probe = kdb.Point(center.x + 1000, center.y + 2000)
    if transform * probe != kdb.Point(-2000, -1000):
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
    if die_bounds_um is None or len(die_bounds_um) != 4:
        raise ValueError("Four original die bounds are required to exclude chip borders from 10/0.")
    die_interiors = kdb.Region()
    for die in die_bounds_um:
        die_interiors |= kdb.Region(kdb.DBox(*die).to_itype(dbu)).transformed(transform)
    die_interiors = die_interiors.merged()
    if not (die_interiors - footprint_region).is_empty():
        raise ValueError("The die interiors exceed the nominal unit-cell footprint.")
    chip_borders = footprint_region - die_interiors
    if inversion_domain == "unit_cell":
        domain = footprint_region.dup()
    elif inversion_domain == "die_interiors":
        domain = die_interiors.dup()
    else:
        raise ValueError("Inversion domain must be 'unit_cell' or 'die_interiors'.")
    if not (domain - footprint_region).is_empty():
        raise ValueError("The inversion domain exceeds the unit-cell footprint.")

    if not math.isfinite(outline_half_width_um) or outline_half_width_um < 0:
        raise ValueError("The outline half width must be finite and nonnegative.")
    half_width_dbu = round(outline_half_width_um / dbu)
    outline_band = kdb.Region()
    outline_count = 0
    outline_boxes = []
    if global11_outline_source is not None:
        outlines = global11_outline_source.merged()
        if not (outlines - source[11, 0]).is_empty():
            raise ValueError("The selected optical outlines must come from source 11/0.")
        for opening in outlines.each():
            optical = kdb.Region(opening)
            inset = optical.sized(-half_width_dbu, 2)
            if inset.is_empty():
                raise ValueError("Outline half width removes an optical opening; reduce it.")
            outline_band |= optical.sized(half_width_dbu, 2) - inset
            outline_count += 1
            box = opening.bbox()
            outline_boxes.append([v * dbu for v in (box.left, box.bottom, box.right, box.top)])
        outline_band = outline_band.transformed(transform).merged()
        if not (outline_band - die_interiors).is_empty():
            raise ValueError("The outline band crosses a chip border; reduce its half width.")

    layout = kdb.Layout()
    layout.dbu = dbu
    cell = layout.create_cell(UNIT_CELL_NAME)
    transformed, final, areas = {}, {}, {}
    for layer, original in sorted(source.items()):
        rotated = original.transformed(transform)
        allowed = border_envelope if layer == (3, 0) else footprint_region
        if not (rotated - allowed).is_empty():
            raise ValueError(f"Layer {layer} exceeds its allowed footprint; geometry was not clipped.")
        layer_domain = (domain & die_interiors) if layer == (10, 0) else domain
        if layer == (10, 0) and not (rotated - die_interiors).is_empty():
            raise ValueError("Source 10/0 extends beyond the die interiors; check the source borders.")
        if layer in INVERTED_LAYERS:
            result = ((rotated - layer_domain) | (layer_domain - rotated)).merged()
        else:
            result = rotated
        if layer in INVERTED_LAYERS:
            if not ((rotated ^ result) ^ layer_domain).is_empty():
                raise ValueError(f"Incorrect polarity inversion on layer {layer}.")
        elif not (rotated ^ result).is_empty():
            raise ValueError(f"Unexpected change to layer {layer}.")
        if layer == (10, 0):
            result = (result | outline_band).merged()
        if layer == (10, 0) and not (result & chip_borders).is_empty():
            raise ValueError("Chip borders must be absent from the prepared 10/0 mask.")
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
        if not (moved_vias - final[11, 0]).is_empty():
            raise ValueError("The source VIA geometry must be preserved on 11/0 without inversion.")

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
        "transform_order": ["rotate 90 degrees clockwise about device center", "mirror left-right", "center at (0,0)"],
        "coordinate_rule": "x_out = -(y_source - center_y); y_out = -(x_source - center_x)",
        "inversion_domain": inversion_domain,
        "layer10_inversion_domain": "four die interiors; chip borders and streets excluded",
        "source_die_bounds_um": [list(die) for die in die_bounds_um],
        "chip_borders_included": {"8/0": inversion_domain == "unit_cell", "10/0": False},
        "layer10_outline_band": {
            "source_layer": [11, 0],
            "scope": "global-beam optical openings only",
            "opening_count": outline_count,
            "half_width_um": half_width_dbu * dbu,
            "total_width_um": 2 * half_width_dbu * dbu,
            "source_bounds_um": outline_boxes,
            "band_area_um2": outline_band.area() * dbu**2,
        },
        "inverted_layers": [list(layer) for layer in INVERTED_LAYERS],
        "source_via_count": source_via_count,
        "layer11_polarity": "preserved from source; not inverted",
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
    fig.suptitle("Device unit cell: 90° clockwise rotation, then left-right mirror")
    fig.tight_layout()
    return fig, axes
