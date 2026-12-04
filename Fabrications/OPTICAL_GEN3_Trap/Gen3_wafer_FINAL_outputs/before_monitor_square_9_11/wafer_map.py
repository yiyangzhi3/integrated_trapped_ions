"""Reusable, hierarchical wafer placeholders. Public dimensions are in mm; GDS is in µm."""

from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import os

import gdstk
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import PolyCollection
import numpy as np


# Drawing guides only; do not expose these layers as mask features.
WAFER_LAYER = (9000, 0)
UM_PER_MM = 1000.0


@dataclass
class WaferMap:
    unit_cell: gdstk.Cell
    mask_array: gdstk.Cell
    drawing: gdstk.Cell
    references: dict
    positions: list
    wafer_vertices_mm: np.ndarray
    die_size_mm: tuple
    pitch_mm: tuple
    diameter_mm: float
    flat_length_mm: float
    background_polygons: list = field(default_factory=list)
    chip_text_polygons: list = field(default_factory=list)
    chip_label_records: list = field(default_factory=list)
    chip_credit_records: list = field(default_factory=list)
    contour_width_um: float = 10.0
    flat_text_polygons: list = field(default_factory=list)
    flat_text_records: list = field(default_factory=list)


def build_wafer_map(
    die_x_mm=11.9949,
    die_y_mm=24.2522,
    columns=11,
    rows=3,
    diameter_mm=152.4,
    flat_length_mm=57.5,
    street_x_mm=0.0,
    street_y_mm=0.0,
    contour_width_um=10.0,
):
    """Center the middle die at (0, 0), retaining every grid position.

    The flat is a horizontal chord at negative Y. Its default length is an
    illustrative drawing parameter, not a wafer procurement specification.
    Streets add to the center-to-center pitch; the die dimensions stay fixed.
    """
    if any(not isinstance(n, int) or n < 1 or n % 2 != 1 for n in (columns, rows)):
        raise ValueError("Use positive odd column/row counts to center a die at (0, 0).")
    values = (die_x_mm, die_y_mm, diameter_mm, flat_length_mm,
              street_x_mm, street_y_mm)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("All dimensions must be finite.")
    if min(die_x_mm, die_y_mm, diameter_mm) <= 0:
        raise ValueError("Die dimensions and wafer diameter must be positive.")
    if min(street_x_mm, street_y_mm) < 0:
        raise ValueError("Streets must be nonnegative.")
    if not 0 < flat_length_mm < diameter_mm:
        raise ValueError("Flat length must be between zero and the wafer diameter.")
    if not np.isfinite(contour_width_um) or contour_width_um <= 0:
        raise ValueError("The visual-only wafer contour width must be finite and positive.")

    radius = diameter_mm / 2
    flat_y = -np.sqrt(radius**2 - (flat_length_mm / 2)**2)
    start = np.arctan2(flat_y, flat_length_mm / 2)
    # Include the cardinal points exactly, including the two Y=0 vertices.
    angles = np.unique(np.r_[np.linspace(start, np.pi - start, 1201),
                             0.0, np.pi / 2, np.pi])
    wafer = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    pitch_x, pitch_y = die_x_mm + street_x_mm, die_y_mm + street_y_mm

    unit = gdstk.Cell("UNIT_CELL_MASK")
    array = gdstk.Cell("MASK_ARRAY")
    drawing = gdstk.Cell("WAFER_MAP")
    # A thin closed path, never a filled wafer disk. The closing segment is
    # the bottom flat. This guide is outside MASK_ARRAY and all exposure files.
    drawing.add(gdstk.FlexPath(
        np.vstack((wafer, wafer[0])) * UM_PER_MM, contour_width_um,
        joins="miter", ends="flush", simple_path=True,
        layer=WAFER_LAYER[0], datatype=WAFER_LAYER[1],
    ))
    drawing.add(gdstk.Reference(array))
    references, positions = {}, []
    for row in range(-(rows // 2), rows // 2 + 1):
        for column in range(-(columns // 2), columns // 2 + 1):
            x, y = column * pitch_x, row * pitch_y
            corners = np.array([
                [x - die_x_mm / 2, y - die_y_mm / 2],
                [x + die_x_mm / 2, y - die_y_mm / 2],
                [x + die_x_mm / 2, y + die_y_mm / 2],
                [x - die_x_mm / 2, y + die_y_mm / 2],
            ])
            inside = bool(np.all(np.linalg.norm(corners, axis=1) <= radius + 1e-9)
                          and np.all(corners[:, 1] >= flat_y - 1e-9))
            origin = (x * UM_PER_MM, y * UM_PER_MM)
            ref = gdstk.Reference(unit, origin=origin)
            array.add(ref)
            references[column, row] = ref
            positions.append(dict(column=column, row=row, x_mm=x, y_mm=y,
                                  fully_on_wafer=inside))
    return WaferMap(unit, array, drawing, references, positions, wafer,
                    (die_x_mm, die_y_mm), (pitch_x, pitch_y),
                    diameter_mm, flat_length_mm, contour_width_um=contour_width_um)


def attach_unit_cell_gds(layout, path, cell_name=None, center_um=None, rotation_deg=0,
                         allowed_overhang_um=0.0):
    """Replace shared mask contents with one imported hierarchical GDS cell.

    Set cell_name when the source has multiple top cells. By default its bounding
    box center is moved to the die center; center_um overrides that registration
    point in source µm. Rotation is applied about that point. Geometry is never
    rescaled to fit or clipped. Updates all 33 existing references immediately.
    allowed_overhang_um explicitly permits a small existing border overhang;
    the nominal guide dimensions and grid pitch are not changed.
    """
    source = gdstk.read_gds(str(path), unit=1e-6)
    if cell_name is None:
        tops = source.top_level()
        if len(tops) != 1:
            raise ValueError("Source has multiple top cells; specify cell_name.")
        cell = tops[0]
    else:
        cells = {c.name: c for c in source.cells}
        if cell_name not in cells:
            raise ValueError(f"Cell {cell_name!r} not found; available: {list(cells)}")
        cell = cells[cell_name]
    bounds = cell.bounding_box()
    if bounds is None:
        raise ValueError("The selected source cell has no geometry.")
    center = np.mean(bounds, axis=0) if center_um is None else np.asarray(center_um)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("center_um must contain two finite coordinates.")
    if not np.isfinite(rotation_deg):
        raise ValueError("rotation_deg must be finite.")
    if not np.isfinite(allowed_overhang_um) or allowed_overhang_um < 0:
        raise ValueError("allowed_overhang_um must be finite and nonnegative.")
    # Give imported cells unique names without changing their internal references.
    occupied = {c.name for c in layout.drawing.dependencies(True)} | {layout.drawing.name}
    for index, imported in enumerate(source.cells):
        candidate = f"IMPORTED_{index:04d}"
        while candidate in occupied:
            candidate += "_"
        imported.name = candidate
        occupied.add(candidate)
    angle = np.deg2rad(rotation_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    reference = gdstk.Reference(cell, origin=-(rotation @ center), rotation=angle)
    new_bounds = reference.bounding_box()
    half_size = np.array(layout.die_size_mm) * 500 + allowed_overhang_um
    if np.any(np.asarray(new_bounds)[0] < -half_size - 1e-6) or np.any(
        np.asarray(new_bounds)[1] > half_size + 1e-6
    ):
        raise ValueError("Imported geometry exceeds the die footprint; check registration/rotation.")
    existing = (list(layout.unit_cell.polygons) + list(layout.unit_cell.paths)
                + list(layout.unit_cell.labels) + list(layout.unit_cell.references))
    if existing:
        layout.unit_cell.remove(*existing)
    layout.unit_cell.add(reference)
    return reference


def attach_alignment_unit_variants(layout, paths, alignment_by_unit=None,
                                    default_alignment="OPEN", rotation_deg=0,
                                    allowed_overhang_um=0.04):
    """Select an OPEN/CLOSED unit at each signed (column, row) wafer location.

    Both GDS units must already share the same centered coordinate system.
    Each variant is imported once and shared by every placement using it.
    """
    default_alignment = default_alignment.upper()
    overrides = dict(alignment_by_unit or {})
    if set(paths) != {"OPEN", "CLOSED"} or default_alignment not in paths:
        raise ValueError("Provide OPEN and CLOSED GDS paths and a valid default.")
    unknown = set(overrides) - set(layout.references)
    if unknown:
        raise ValueError(f"Unknown wafer unit locations: {sorted(unknown)}")
    modes = {key: str(overrides.get(key, default_alignment)).upper()
             for key in layout.references}
    if any(mode not in paths for mode in modes.values()):
        raise ValueError("Every alignment selection must be OPEN or CLOSED.")
    if not np.isfinite(rotation_deg) or not np.isfinite(allowed_overhang_um) or allowed_overhang_um < 0:
        raise ValueError("Rotation and overhang must be finite, with nonnegative overhang.")
    cells = {}
    for mode in ("OPEN", "CLOSED"):
        library = gdstk.read_gds(str(paths[mode]), unit=1e-6)
        if len(library.top_level()) != 1:
            raise ValueError(f"{mode} GDS must contain exactly one top cell.")
        source = library.top_level()[0]
        for index, cell in enumerate(library.cells):
            cell.name = f"SRC_ALIGN_{mode}_{index:04d}"
        wrapper = gdstk.Cell(f"UNIT_CELL_{mode}")
        reference = gdstk.Reference(source, rotation=np.deg2rad(rotation_deg))
        bounds = reference.bounding_box()
        half_size = np.array(layout.die_size_mm) * 500 + allowed_overhang_um
        if bounds is None or np.any(np.asarray(bounds)[0] < -half_size - 1e-6) or np.any(
                np.asarray(bounds)[1] > half_size + 1e-6):
            raise ValueError(f"{mode} unit exceeds its centered nominal footprint.")
        wrapper.add(reference)
        cells[mode] = wrapper
    # Mutate references only after every input and both imports pass validation.
    for key, reference in layout.references.items():
        reference.cell = cells[modes[key]]
    for position in layout.positions:
        position["alignment"] = modes[position["column"], position["row"]]
    layout.unit_cell = cells[default_alignment]
    return cells


def export_alignment_wafer_versions(layout, variant_cells, output_dir):
    """Export all-OPEN and all-CLOSED masks, then restore the selected mixed map."""
    saved = {key: ref.cell for key, ref in layout.references.items()}
    paths = {}
    try:
        for mode in ("OPEN", "CLOSED"):
            for key, reference in layout.references.items():
                selection = variant_cells[mode]
                reference.cell = selection[key] if isinstance(selection, dict) else selection
            paths[mode] = export_mask_array(
                layout, output_dir, stem=f"wafer_mask_alignment_{mode.lower()}")
    finally:
        for key, reference in layout.references.items():
            reference.cell = saved[key]
    return paths


def attach_layer_alignment_variants(layout, paths, open_units_by_layer,
                                    rotation_deg=0, allowed_overhang_um=0.04,
                                    monitor13_paths=None, monitor13_units=()):
    """Independently select alignment, optionally moving selected unit squares to 13/0.

    The prepared CLOSED device is shared by all variants. Selected layers add
    only the registered alignment aperture template, also shared by reference.
    """
    required_layers = {(8, 0), (10, 0), (11, 0), (12, 0)}
    layers = tuple(sorted(open_units_by_layer))
    if (set(paths) != {"OPEN", "CLOSED"}
            or not required_layers.issubset(layers)
            or not set(layers).issubset(required_layers | {(9, 0), (13, 0)})):
        raise ValueError("Provide OPEN/CLOSED paths and selections for 8/0,10/0,11/0,12/0, optionally 9/0 and 13/0.")
    monitor13_units = set(monitor13_units)
    if monitor13_units - set(layout.references):
        raise ValueError("Unknown wafer locations in the 13/0 monitor-square selection.")
    if monitor13_units and monitor13_paths is None:
        raise ValueError("Selected 13/0 monitor units require their prepared variants.")
    if monitor13_paths is not None and (set(monitor13_paths) != {"OPEN", "CLOSED"} or (13, 0) not in layers):
        raise ValueError("Provide both 13/0-monitor alignment variants and include layer 13/0.")
    selected = {layer: set(open_units_by_layer[layer]) for layer in layers}
    for layer, locations in selected.items():
        unknown = locations - set(layout.references)
        if unknown:
            raise ValueError(f"Unknown alignment locations for {layer}: {sorted(unknown)}")
    if not np.isfinite(rotation_deg) or not np.isfinite(allowed_overhang_um) or allowed_overhang_um < 0:
        raise ValueError("Rotation and overhang must be finite, with nonnegative overhang.")
    report = json.loads(Path(paths["OPEN"]).with_suffix(".json").read_text())
    dbu = report["dbu_um"]
    vertices = report["alignment"]["pattern_vertices_unit_dbu"]
    if not vertices:
        raise ValueError("No prepared alignment aperture template was exported.")
    closed_library = gdstk.read_gds(str(paths["CLOSED"]), unit=1e-6)
    if len(closed_library.top_level()) != 1:
        raise ValueError("CLOSED unit must have exactly one top cell.")
    closed = closed_library.top_level()[0]
    for index, cell in enumerate(closed_library.cells):
        cell.name = f"SRC_CLOSED_{index:04d}"
    angle = np.deg2rad(rotation_deg)
    closed_ref = gdstk.Reference(closed, rotation=angle)
    bounds = closed_ref.bounding_box()
    half_size = np.array(layout.die_size_mm) * 500 + allowed_overhang_um
    if bounds is None or np.any(np.asarray(bounds)[0] < -half_size - 1e-6) or np.any(
            np.asarray(bounds)[1] > half_size + 1e-6):
        raise ValueError("The registered unit exceeds its nominal footprint.")
    monitor13_closed = None
    if monitor13_paths is not None:
        monitor_library = gdstk.read_gds(str(monitor13_paths["CLOSED"]), unit=1e-6)
        if len(monitor_library.top_level()) != 1:
            raise ValueError("The 13/0-monitor CLOSED unit must have one top cell.")
        monitor13_closed = monitor_library.top_level()[0]
        for index, cell in enumerate(monitor_library.cells):
            cell.name = f"SRC_MONITOR13_CLOSED_{index:04d}"
        bounds = gdstk.Reference(monitor13_closed, rotation=angle).bounding_box()
        if bounds is None or np.any(np.asarray(bounds)[0] < -half_size - 1e-6) or np.any(
                np.asarray(bounds)[1] > half_size + 1e-6):
            raise ValueError("The 13/0-monitor unit exceeds its nominal footprint.")
    aperture_cells = {}
    for layer in layers:
        cell = gdstk.Cell(f"ALIGNMENT_L{layer[0]}_OPEN")
        cell.add(*(gdstk.Polygon(np.asarray(points) * dbu, layer=layer[0], datatype=layer[1])
                   for points in vertices))
        aperture_cells[layer] = cell
    codes = {key: "".join("O" if key in selected[layer] else "C" for layer in layers)
             for key in layout.references}
    # Include uniform variants for the optional all-OPEN/all-CLOSED exports.
    variants = {}
    for code in sorted(set(codes.values()) | {"O" * len(layers), "C" * len(layers)}):
        for suffix, base in [("", closed)] + ([("_M13", monitor13_closed)] if monitor13_closed is not None else []):
            cell = gdstk.Cell(f"UNIT_ALIGNMENT_{code}{suffix}")
            cell.add(gdstk.Reference(base, rotation=angle))
            for state, layer in zip(code, layers):
                if state == "O":
                    cell.add(gdstk.Reference(aperture_cells[layer], rotation=angle))
            variants[code + suffix] = cell
    for key, reference in layout.references.items():
        reference.cell = variants[codes[key] + ("_M13" if key in monitor13_units else "")]
    for position in layout.positions:
        key = (position["column"], position["row"])
        position.pop("alignment", None)
        for layer in layers:
            position[f"alignment_{layer[0]}_{layer[1]}"] = "OPEN" if key in selected[layer] else "CLOSED"
        if monitor13_closed is not None:
            position["monitor_square_layer"] = "13/0" if key in monitor13_units else "11/0"
    layout.unit_cell = variants["C" * len(layers)]
    return variants


def add_solid_wafer_background(layout, layers=((8, 0), (10, 0), (11, 0))):
    """Fill the wafer/flat outline outside all nominal unit footprints.

    This is exposure geometry on the requested mask layers, not a drawing guide.
    Chip interiors and streets inside a unit are left to its device mask.
    """
    wafer = gdstk.Polygon(layout.wafer_vertices_mm * UM_PER_MM)
    width, height = np.array(layout.die_size_mm) * UM_PER_MM
    footprints = [gdstk.rectangle(
        (p["x_mm"] * UM_PER_MM - width / 2, p["y_mm"] * UM_PER_MM - height / 2),
        (p["x_mm"] * UM_PER_MM + width / 2, p["y_mm"] * UM_PER_MM + height / 2),
    ) for p in layout.positions]
    # Split at the existing Y=0 cardinal vertices before subtracting the tiled
    # units. Each half has an open notch, avoiding a hole bridge that would add
    # a rounded intersection point to the circular outer edge during GDS write.
    radius = layout.diameter_mm * UM_PER_MM / 2
    halves = (gdstk.rectangle((-radius, 0), (radius, radius)),
              gdstk.rectangle((-radius, -radius), (radius, 0)))
    background = []
    for half in halves:
        part = gdstk.boolean(wafer, half, "and", precision=0.001)
        background.extend(gdstk.boolean(part, footprints, "not", precision=0.001))
    new_polygons = []
    for layer, datatype in layers:
        for polygon in background:
            copy = polygon.copy()
            copy.layer, copy.datatype = layer, datatype
            new_polygons.append(copy)
    if layout.background_polygons:
        layout.mask_array.remove(*layout.background_polygons)
    layout.mask_array.add(*new_polygons)
    layout.background_polygons = new_polygons
    return new_polygons


def clear_solid_wafer_background(layout):
    """Remove a prior wafer fill when rerunning placement in an existing kernel."""
    if layout.background_polygons:
        layout.mask_array.remove(*layout.background_polygons)
    layout.background_polygons = []


def add_wafer_flat_text(layout, text="WAFER FLAT HERE", height_um=2000.0,
                        edge_offset_um=2000.0, center_x_um=0.0,
                        layers=((8, 0), (10, 0), (11, 0), (12, 0))):
    """Add upright fabricated text just inside the bottom flat on final masks.

    Dimensions are in wafer coordinates, after device transforms/inversion.
    edge_offset_um is the distance from the flat to the actual text bottom.
    Reruns replace only the label owned by this function.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Flat-reference text must contain visible characters.")
    if (not all(np.isfinite(v) for v in (height_um, edge_offset_um, center_x_um))
            or height_um <= 0 or edge_offset_um < 0):
        raise ValueError("Use positive text height, nonnegative offset and finite coordinates.")
    layers = tuple(dict.fromkeys(layers))
    if not layers:
        raise ValueError("Select at least one exposure layer for the flat text.")
    raw = gdstk.text(text, height_um, (0, 0))
    if not raw:
        raise ValueError("The flat-reference text produced no polygons.")
    points = np.concatenate([p.points for p in raw])
    low, high = points.min(axis=0), points.max(axis=0)
    flat_y_um = float(layout.wafer_vertices_mm[0, 1] * UM_PER_MM)
    shift = np.array((center_x_um - (low[0] + high[0]) / 2,
                      flat_y_um + edge_offset_um - low[1]))
    # All exports use a 1 nm grid. Check the actual snapped label geometry.
    label = [gdstk.Polygon(np.rint((p.points + shift) / 0.001) * 0.001) for p in raw]
    wafer = gdstk.Polygon(layout.wafer_vertices_mm * UM_PER_MM)
    if gdstk.boolean(label, wafer, "not", precision=0.001):
        raise ValueError("Flat-reference text leaves the wafer outline; adjust size/position.")
    width, height = np.asarray(layout.die_size_mm) * UM_PER_MM
    footprints = [gdstk.rectangle(
        (p["x_mm"] * UM_PER_MM - width / 2, p["y_mm"] * UM_PER_MM - height / 2),
        (p["x_mm"] * UM_PER_MM + width / 2, p["y_mm"] * UM_PER_MM + height / 2),
    ) for p in layout.positions]
    if gdstk.boolean(label, footprints, "and", precision=0.001):
        raise ValueError("Flat-reference text overlaps a device unit; adjust its offset.")
    bounds = np.concatenate([p.points for p in label])
    bounds_um = [*bounds.min(axis=0).tolist(), *bounds.max(axis=0).tolist()]
    polygons, records = [], []
    for layer, datatype in layers:
        polygons.extend(gdstk.Polygon(p.points, layer=layer, datatype=datatype) for p in label)
        records.append({
            "text": text, "layer": layer, "datatype": datatype,
            "height_um": float(height_um), "edge_offset_um": float(edge_offset_um),
            "center_x_um": float(center_x_um), "flat_y_um": flat_y_um,
            "bounds_um": bounds_um, "polygon_count": len(label),
            "orientation": "upright in final wafer coordinates",
        })
    if layout.flat_text_polygons:
        layout.mask_array.remove(*layout.flat_text_polygons)
    layout.mask_array.add(*polygons)
    layout.flat_text_polygons, layout.flat_text_records = polygons, records
    return records


def export_visual_wafer_contour(layout, output_dir):
    """Export the wafer/flat contour alone on the non-exposure layer 9000/0."""
    top = gdstk.Cell("WAFER_CONTOUR_VISUAL_ONLY")
    for path in layout.drawing.paths:
        if set(zip(path.layers, path.datatypes)) == {WAFER_LAYER}:
            top.add(path.copy())
    if not top.paths:
        raise ValueError("No visual-only wafer contour was found.")
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    library.add(top)
    path = Path(output_dir) / "wafer_contour_visual_only.gds"
    pending = path.with_name(path.name + ".pending")
    library.write_gds(str(pending), max_points=4094)
    os.replace(pending, path)
    return path


def export_layer_masks(layout, output_dir, layers=((8, 0), (10, 0), (11, 0)),
                       flatten=False, cell_names=None):
    """Export each exposure separately; optionally use one flat, named cell."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for layer, datatype in layers:
        cache = {}

        def filtered(cell):
            if cell in cache:
                return cache[cell]
            copy = gdstk.Cell(f"L{layer}_{datatype}_CELL_{len(cache):04d}")
            cache[cell] = copy
            for polygon in cell.polygons:
                if (polygon.layer, polygon.datatype) == (layer, datatype):
                    copy.add(polygon.copy())
            for path in cell.paths:
                copy.add(*(p for p in path.to_polygons() if (p.layer, p.datatype) == (layer, datatype)))
            for reference in cell.references:
                new_reference = reference.copy()
                new_reference.cell = filtered(reference.cell)
                copy.add(new_reference)
            return copy

        cell_name = (cell_names or {}).get((layer, datatype), f"MASK_L{layer}_{datatype}")
        if flatten:
            top = gdstk.Cell(cell_name)
            top.add(*layout.mask_array.get_polygons(layer=layer, datatype=datatype))
        else:
            top = filtered(layout.mask_array)
            top.name = cell_name
        library = gdstk.Library(unit=1e-6, precision=1e-9)
        library.add(top, *sorted(top.dependencies(True), key=lambda c: c.name))
        path = output_dir / f"wafer_mask_{layer}_{datatype}.gds"
        pending = path.with_name(path.name + ".pending")
        library.write_gds(str(pending), max_points=4094)
        os.replace(pending, path)
        paths[layer, datatype] = path
    return paths


def add_chip_coordinate_text(layout, unit_report, height_um=60,
                             source_offset_um=(0, 200), rotation_deg=0,
                             credit_lines=(), credit_source_offset_um=(-50, 560),
                             credit_line_pitch_um=None):
    """Draw readable source-coordinate text, then transform it with the device.

    Source chip order is Ca1/Ba1 in the first row, Ca2/Ba2 in the second.
    ID text sits near the upper bank; optional credits sit near the input-side
    bank shown by the windows. All text uses the same size, on 8/0 only.
    Its complete polygons undergo CW90 then left/right reflection, so
    glyph orientation follows the mask transformation instead of being reset.
    """
    offset = np.asarray(source_offset_um, dtype=float)
    if not np.isfinite(height_um) or height_um <= 0 or offset.shape != (2,) or not np.all(np.isfinite(offset)):
        raise ValueError("Text height must be positive and offsets must be two finite values.")
    if not np.isfinite(rotation_deg):
        raise ValueError("Text placement rotation must be finite.")
    credit_offset = np.asarray(credit_source_offset_um, dtype=float)
    pitch = 1.25 * height_um if credit_line_pitch_um is None else credit_line_pitch_um
    if credit_offset.shape != (2,) or not np.all(np.isfinite(credit_offset)):
        raise ValueError("Credit offset must contain two finite source coordinates.")
    if credit_lines and (not np.isfinite(pitch) or pitch < height_um):
        raise ValueError("Credit line pitch must be at least the text height.")
    center = np.asarray(unit_report["source_center_um"], dtype=float)
    dbu = unit_report["dbu_um"]
    angle = np.deg2rad(rotation_deg)
    extra_rotation = np.array([[np.cos(angle), -np.sin(angle)],
                               [np.sin(angle), np.cos(angle)]])

    def to_unit(points):
        relative = np.asarray(points, dtype=float) - center
        # Rotate clockwise first, then mirror left/right: (dx,dy)->(-dy,-dx).
        return np.column_stack((-relative[:, 1], -relative[:, 0])) @ extra_rotation.T

    # Recover the exact source alignment apertures from their registered unit
    # template, and locate the leftmost mark of each upper alignment bank.
    source_marks = []
    for vertices in unit_report["alignment"]["pattern_vertices_unit_dbu"]:
        points = np.asarray(vertices, dtype=float) * dbu
        source = np.column_stack((center[0] - points[:, 1], center[1] - points[:, 0]))
        low, high = source.min(axis=0), source.max(axis=0)
        # Marks have 100 x 100 um bounds; exclude the large window rectangles.
        if np.allclose(high - low, (100, 100), atol=1e-6):
            source_marks.append((low + high) / 2)
    names = {1: "Ca1", 2: "Ca2", 3: "Ba1", 4: "Ba2"}
    anchors, credit_anchors, die_polygons = {}, {}, {}
    for number, bounds in enumerate(unit_report["source_die_bounds_um"], start=1):
        x0, y0, x1, y1 = bounds
        candidates = [point for point in source_marks
                      if x0 <= point[0] <= x1 and y0 <= point[1] <= y1]
        if not candidates:
            raise ValueError(f"No alignment pattern found for original die {number}.")
        upper_y = max(point[1] for point in candidates)
        bank = [point for point in candidates if abs(point[1] - upper_y) < 1e-6]
        if len(bank) != 3:
            raise ValueError(f"Expected three marks in the upper bank of original die {number}.")
        anchors[number] = min(bank, key=lambda point: point[0]) + offset
        lower_y = min(point[1] for point in candidates)
        input_bank = [point for point in candidates if abs(point[1] - lower_y) < 1e-6]
        if len(input_bank) != 3:
            raise ValueError(f"Expected three input-side alignment marks for die {number}.")
        credit_anchors[number] = min(input_bank, key=lambda point: point[0]) + credit_offset
        die_polygons[number] = gdstk.Polygon(to_unit(((x0, y0), (x1, y0), (x1, y1), (x0, y1))))
    new_polygons, records, credit_records = [], [], []
    for position in layout.positions:
        column, row = position["column"], position["row"]
        origin = np.array((position["x_mm"], position["y_mm"])) * UM_PER_MM
        reference = layout.references[column, row]
        # Test in unit coordinates, using the current actual OPEN/CLOSED mask.
        mask8 = [p.copy().translate(*(-origin)) for p in reference.get_polygons(layer=8, datatype=0)]
        mask11 = [p.copy().translate(*(-origin)) for p in reference.get_polygons(layer=11, datatype=0)]
        def place_text(label, source_anchor, number, name):
            source_text = gdstk.text(label, height_um, source_anchor, layer=8, datatype=0)
            unit_text = [gdstk.Polygon(to_unit(p.points), layer=8, datatype=0) for p in source_text]
            if gdstk.boolean(unit_text, die_polygons[number], "not", precision=0.001):
                raise ValueError(f"Text {label} crosses its chip border; adjust text height/offset.")
            if gdstk.boolean(unit_text, mask8, "and", precision=0.001):
                raise ValueError(f"Text {label} overlaps existing 8/0 geometry; adjust its offset.")
            if gdstk.boolean(unit_text, mask11, "and", precision=0.001):
                raise ValueError(f"Text {label} overlaps a VIA or optical/alignment opening; adjust its offset.")
            for polygon in unit_text:
                new_polygons.append(polygon.translate(*origin))
            unit_anchor = to_unit([source_anchor])[0]
            return {
                "column": column, "row": row, "original_die": number,
                "chip_name": name, "text": label, "layer": 8, "datatype": 0,
                "height_um": height_um,
                "source_x_um": float(source_anchor[0]), "source_y_um": float(source_anchor[1]),
                "wafer_x_um": float(unit_anchor[0] + origin[0]),
                "wafer_y_um": float(unit_anchor[1] + origin[1]),
            }
        for number, name in names.items():
            records.append(place_text(f"({column}, {row}) {name}", anchors[number], number, name))
            for line_number, line in enumerate(credit_lines):
                source_anchor = credit_anchors[number] + (0, -pitch * line_number)
                record = place_text(line, source_anchor, number, name)
                record["line_number"] = line_number + 1
                credit_records.append(record)
    if layout.chip_text_polygons:
        layout.mask_array.remove(*layout.chip_text_polygons)
    layout.mask_array.add(*new_polygons)
    layout.chip_text_polygons = new_polygons
    layout.chip_label_records = records
    layout.chip_credit_records = credit_records
    return records


def export_chip_label_table(layout, output_dir):
    """Save the source identities and transformed anchors for every chip label."""
    if not layout.chip_label_records:
        raise ValueError("Add chip text before exporting its coordinate table.")
    path = Path(output_dir) / "wafer_chip_labels.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(layout.chip_label_records[0]))
        writer.writeheader()
        writer.writerows(layout.chip_label_records)
    if layout.chip_credit_records:
        credits_path = Path(output_dir) / "wafer_chip_credits.csv"
        with credits_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(layout.chip_credit_records[0]))
            writer.writeheader()
            writer.writerows(layout.chip_credit_records)
    return path


def plot_wafer_map(layout, mask_layers=None):
    """Preview placeholders plus current mask polygons, in millimeters."""
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.patch.set_facecolor("white")
    ax.add_patch(Polygon(layout.wafer_vertices_mm, closed=True,
                         facecolor="none", edgecolor="#26384b", lw=1.8))
    width, height = layout.die_size_mm
    mask_vertices = []
    selected_layers = None if mask_layers is None else set(mask_layers)
    for polygon in layout.mask_array.polygons:
        if selected_layers is None or (polygon.layer, polygon.datatype) in selected_layers:
            mask_vertices.append(polygon.points / UM_PER_MM)
    for position in layout.positions:
        x, y = position["x_mm"], position["y_mm"]
        center = (position["column"], position["row"]) == (0, 0)
        color = "#2563a6" if position["fully_on_wafer"] else "#bd452f"
        ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                               facecolor="#dceafa" if center else "none",
                               edgecolor=color, lw=1.6 if center else 0.8))
        ref = layout.references[position["column"], position["row"]]
        for polygon in ref.get_polygons():
            if selected_layers is None or (polygon.layer, polygon.datatype) in selected_layers:
                mask_vertices.append(polygon.points / UM_PER_MM)
        label = f'({position["column"]:+d}, {position["row"]:+d})'
        if "alignment" in position:
            label += "\n" + position["alignment"]
        elif "alignment_8_0" in position:
            available = tuple(layer for layer in ((8, 0), (9, 0), (10, 0), (11, 0), (12, 0))
                              if f"alignment_{layer[0]}_{layer[1]}" in position)
            displayed = available if selected_layers is None else sorted(selected_layers & set(available))
            if len(displayed) == 1:
                label += "\n" + position[f"alignment_{displayed[0][0]}_0"]
            elif displayed:
                label += "\n" + "/".join(
                    f"{layer[0]}:{position[f'alignment_{layer[0]}_0'][0]}" for layer in displayed)
        ax.text(x, y, label,
                ha="center", va="center", fontsize=7.5, color=color,
                weight="bold" if center else "normal",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
    if mask_vertices:
        ax.add_collection(PolyCollection(mask_vertices, facecolors="#8063ad",
                                        edgecolors="none", alpha=0.7, zorder=1,
                                        rasterized=True))
    ax.axhline(0, color="#748296", lw=0.6, ls="--", zorder=0)
    ax.axvline(0, color="#748296", lw=0.6, ls="--", zorder=0)
    flat_y = layout.wafer_vertices_mm[0, 1]
    ax.plot([-layout.flat_length_mm / 2, layout.flat_length_mm / 2],
            [flat_y, flat_y], color="#26384b", lw=3)
    ax.text(0, flat_y - 4, "FLAT  /  −Y", ha="center", va="top", fontsize=10)
    radius = layout.diameter_mm / 2
    max_x = max(radius, max(abs(p["x_mm"]) + width / 2 for p in layout.positions))
    max_y = max(radius, max(abs(p["y_mm"]) + height / 2 for p in layout.positions))
    ax.set(xlim=(-max_x - 8, max_x + 8), ylim=(-max_y - 10, max_y + 8),
           xlabel="X (mm)", ylabel="Y (mm)", aspect="equal")
    columns = len({p["column"] for p in layout.positions})
    rows = len({p["row"] for p in layout.positions})
    layer_note = "" if selected_layers is None else "  |  preview " + ", ".join(
        f"{layer}/{datatype}" for layer, datatype in sorted(selected_layers))
    ax.set_title(f'6-inch wafer map  |  {columns} columns × {rows} rows\n'
                 f'Unit cell: X = {width:.4f} mm, Y = {height:.4f} mm' + layer_note, pad=16)
    inside = sum(p["fully_on_wafer"] for p in layout.positions)
    fig.text(0.5, 0.035,
             f'{inside}/{len(layout.positions)} complete dies on wafer  •  '
             'Shared mask variants; center unit at (0, 0)\n'
             f'Pitch: {layout.pitch_mm[0]:.4f} × {layout.pitch_mm[1]:.4f} mm  •  '
             f'Flat length: {layout.flat_length_mm:g} mm (adjustable)',
             ha="center", fontsize=10, color="#40536b")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig, ax


def export_wafer_map(layout, output_dir, stem="wafer_map"):
    """Export a hierarchy-preserving GDS and a signed-index position table.

    WAFER_MAP includes only the visual wafer contour on 9000/0 in addition to
    MASK_ARRAY. Unit-footprint and coordinate-label guide layers are omitted.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    library.add(layout.drawing, *sorted(layout.drawing.dependencies(True), key=lambda c: c.name))
    gds_path = output_dir / f"{stem}.gds"
    # The imported unit is already verified on a 1-nm grid. Keep its polygons
    # intact instead of re-fracturing fine optical curves at the old 199 limit.
    pending = gds_path.with_name(gds_path.name + ".pending")
    library.write_gds(str(pending), max_points=4094)
    os.replace(pending, gds_path)
    csv_path = output_dir / f"{stem}_positions.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(layout.positions[0]))
        writer.writeheader()
        writer.writerows(layout.positions)
    return gds_path, csv_path


def export_mask_array(layout, output_dir, stem="wafer_mask"):
    """Export the populated mask array and its dependencies without wafer guides."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not any(ref.bounding_box() is not None for ref in layout.references.values()):
        raise ValueError("Attach the device mask before exporting the exposure array.")
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    library.add(layout.mask_array, *sorted(layout.mask_array.dependencies(True), key=lambda cell: cell.name))
    path = output_dir / f"{stem}.gds"
    pending = path.with_name(path.name + ".pending")
    library.write_gds(str(pending), max_points=4094)
    os.replace(pending, path)
    return path
