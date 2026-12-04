"""Whole-device alignment OPEN/CLOSED variants using the existing 8/0 apertures."""

import hashlib
import json
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb

from device_wafer_mask import _atomic_bytes, prepare_wafer_unit

ALIGNMENT_LAYERS = ((8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0))


def make_alignment_variants(component, templates_by_die, source_via_region=None):
    """Match source8/0 openings on every participating layer, or close the entire pattern.

    Source 8/0 and 10/0 represent material; 9/0, 11/0, 12/0 and 13/0 are apertures.
    OPEN subtracts from 8/0 and 10/0 and adds to 9/0, 11/0, 12/0 and 13/0. After wafer
    inversion of 8/0 and 10/0, all participating aperture masks have identical patterns.
    CLOSED fills 8/0 and 10/0 and removes 9/0, 11/0, 12/0 and 13/0 in the same pattern.
    No geometry outside the recorded alignment templates is changed.
    """
    source = {}
    for index in component.kcl.layout.layer_indices():
        info = component.kcl.layout.get_info(index)
        shapes = kdb.Region(component.begin_shapes_rec(index))
        if not shapes.is_empty():
            source[info.layer, info.datatype] = shapes
    if set(templates_by_die) != {1, 2, 3, 4}:
        raise ValueError("Alignment templates are required for all four chip dies.")
    patterns_by_die = {
        die: (template - source[8, 0]).merged()
        for die, template in templates_by_die.items()
    }
    pattern = kdb.Region()
    for die, aperture in patterns_by_die.items():
        if aperture.is_empty():
            raise ValueError(f"No existing 8/0 alignment aperture found in die {die}.")
        pattern |= aperture
    pattern = pattern.merged()
    if source_via_region is not None and not (pattern & source_via_region).is_empty():
        raise ValueError("An alignment pattern overlaps a ground VIA.")
    active_layers = tuple(layer for layer in ALIGNMENT_LAYERS if layer in source)
    variants = {}
    for mode in ("OPEN", "CLOSED"):
        cell = gf.Component()
        for layer, original in sorted(source.items()):
            if layer in ALIGNMENT_LAYERS:
                add_pattern = (mode == "OPEN") == (layer not in ((8, 0), (10, 0)))
                result = (original | pattern) if add_pattern else (original - pattern)
                result = result.merged()
                expected = pattern if add_pattern else kdb.Region()
                if not ((result & pattern) ^ expected).is_empty():
                    raise ValueError(f"Incorrect {mode} alignment pattern on {layer}.")
                if not ((result ^ original) - pattern).is_empty():
                    raise ValueError(f"Alignment operation changed unrelated geometry on {layer}.")
            else:
                result = original
            cell.add_polygon(result, layer=layer)
        variants[mode] = cell
    report = {
        "layers": [list(layer) for layer in active_layers],
        "scope": "entire existing 8/0 alignment pattern: windows, squares and crosses",
        "selection_scope": "one OPEN/CLOSED setting per whole four-chip wafer unit",
        "dbu_um": component.kcl.dbu,
        "pattern_area_um2": pattern.area() * component.kcl.dbu**2,
        "pattern_polygons_per_die": {str(die): aperture.count() for die, aperture in patterns_by_die.items()},
        "pattern_vertices_dbu": [
            [[point.x, point.y] for point in polygon.each_point_hull()]
            for polygon in pattern.each()
        ],
    }
    return variants, pattern, report


def export_source_variants(variants, output_dir, report):
    """Export both source polarities without opening KLayout."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for mode, component in variants.items():
        layout = kdb.Layout()
        layout.dbu = component.kcl.dbu
        top = layout.create_cell(f"DEVICE_ALIGNMENT_{mode}")
        for index in component.kcl.layout.layer_indices():
            info = component.kcl.layout.get_info(index)
            shapes = kdb.Region(component.begin_shapes_rec(index))
            if not shapes.is_empty():
                top.shapes(layout.layer(info.layer, info.datatype)).insert(shapes)
        path = output_dir / f"device_source_alignment_{mode.lower()}.gds"
        pending = path.with_name(path.name + ".verify.gds")
        layout.write(str(pending))
        check = kdb.Layout()
        check.read(str(pending))
        for info in layout.layer_infos():
            expected = kdb.Region(top.begin_shapes_rec(layout.layer(info)))
            actual = kdb.Region(check.top_cell().begin_shapes_rec(check.layer(info)))
            if not (expected ^ actual).is_empty():
                raise ValueError(f"Source GDS round trip changed layer {info}.")
        _atomic_bytes(path, pending.read_bytes())
        pending.unlink()
        paths[mode] = path
    source_report = dict(report)
    source_report["source_gds_sha256"] = {
        mode: hashlib.sha256(path.read_bytes()).hexdigest() for mode, path in paths.items()
    }
    _atomic_bytes(output_dir / "alignment_source_variants.json",
                  (json.dumps(source_report, indent=2) + "\n").encode())
    return paths


def export_prepared_alignment_variants(variants, pattern_source, source_report,
                                      output_dir, footprint_um, die_bounds_um,
                                      source_via_region, source_via_count,
                                      selected_mode="OPEN", outline_report=None):
    """Prepare both source versions with the common registered wafer transform."""
    selected_mode = selected_mode.upper()
    if selected_mode not in variants:
        raise ValueError("The selected alignment mode must be OPEN or CLOSED.")
    output_dir = Path(output_dir)
    paths, reports, layouts = {}, {}, {}
    for mode in ("OPEN", "CLOSED"):
        path = output_dir / f"device_unit_alignment_{mode.lower()}.gds"
        layout, top, report = prepare_wafer_unit(
            variants[mode], path, footprint_um=footprint_um,
            inversion_domain="unit_cell", die_bounds_um=die_bounds_um,
            source_via_region=source_via_region, source_via_count=source_via_count,
            layer3_x_overhang_um=0.04,
        )
        center = report["source_center_um"]
        transform = (kdb.Trans(2, True, 0, 0) * kdb.Trans(3, False, 0, 0)
                     * kdb.Trans(-round(center[0] / layout.dbu), -round(center[1] / layout.dbu)))
        pattern = pattern_source.transformed(transform).merged()
        expected = pattern if mode == "OPEN" else kdb.Region()
        for layer in map(tuple, source_report["layers"]):
            actual = kdb.Region(top.begin_shapes_rec(layout.layer(*layer))) & pattern
            if not (actual ^ expected).is_empty():
                raise ValueError(f"Prepared {mode} alignment does not match 8/0 on {layer}.")
        report["alignment_mode"] = mode
        metadata_keys = ("metal_geometry", "electrode_gap_mask9", "electrode_gap_mask12", "optical_mask12", "border_input_mask13",
                         "layer8_openings", "layer10_optical_outline", "layer11_chip_borders", "monitor_square")
        report["alignment"] = {key: value for key, value in source_report.items()
                               if key not in ("pattern_vertices_dbu", *metadata_keys)}
        for key in metadata_keys:
            if key in source_report:
                report[key] = source_report[key]
        if "monitor_square" in report:
            report["monitor_square"] = dict(report["monitor_square"])
            square = kdb.Region(kdb.DBox(*report["monitor_square"]["source_bounds_um"]).to_itype(layout.dbu))
            square = square.transformed(transform)
            report["monitor_square"]["unit_vertices_dbu"] = [
                [[point.x, point.y] for point in polygon.each_point_hull()]
                for polygon in square.each()
            ]
        if "optical_mask12" in report:
            report["chip_borders_included"]["12/0"] = bool(
                report["optical_mask12"].get("includes_chip_borders", False))
        if "layer11_chip_borders" in report:
            report["chip_borders_included"]["11/0"] = bool(
                report["layer11_chip_borders"].get("includes_chip_borders", False))
        if "border_input_mask13" in report:
            report["chip_borders_included"]["13/0"] = bool(
                report["border_input_mask13"].get("includes_chip_borders", False))
        report["alignment"]["pattern_vertices_unit_dbu"] = [
            [[point.x, point.y] for point in polygon.each_point_hull()]
            for polygon in pattern.each()
        ]
        if outline_report is not None:
            report["layer10_outline_band"] = outline_report
        _atomic_bytes(path.with_suffix(".json"), (json.dumps(report, indent=2) + "\n").encode())
        paths[mode], reports[mode], layouts[mode] = path, report, layout
    # Check that OPEN/CLOSED differ only by the common alignment pattern.
    for info in layouts["OPEN"].layer_infos():
        layer = (info.layer, info.datatype)
        open_shapes = kdb.Region(layouts["OPEN"].top_cell().begin_shapes_rec(layouts["OPEN"].layer(*layer)))
        closed_shapes = kdb.Region(layouts["CLOSED"].top_cell().begin_shapes_rec(layouts["CLOSED"].layer(*layer)))
        difference = open_shapes ^ closed_shapes
        if layer in ALIGNMENT_LAYERS:
            difference ^= pattern
        if not difference.is_empty():
            raise ValueError(f"OPEN/CLOSED variants differ outside the alignment pattern on {layer}.")
    # Keep the existing single-unit path usable for other notebooks.
    _atomic_bytes(output_dir / "device_unit_cell.gds", paths[selected_mode].read_bytes())
    _atomic_bytes(output_dir / "device_unit_cell.json",
                  (json.dumps(reports[selected_mode], indent=2) + "\n").encode())
    bundle = {
        "selected_mode": selected_mode,
        "footprint_um": list(footprint_um),
        "unit_files": {mode: path.name for mode, path in paths.items()},
        "reports": {mode: path.with_suffix(".json").name for mode, path in paths.items()},
    }
    _atomic_bytes(output_dir / "alignment_unit_variants.json", (json.dumps(bundle, indent=2) + "\n").encode())
    return paths, reports
