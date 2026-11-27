GEN3 FINAL WAFER — 2026-11-26

CURRENT MASK DELIVERY
TRAP.gds:8/0, cell TRAP. GAP.gds:9/0, cell GAP. GND.gds:10/0, cell GND.
VIAS.gds:11/0, cell VIAS. CLEAR.gds:12/0, cell CLEAR.
Every single-layer wafer exposure has exactly one flattened cell and no
references or other layers. Files are saved directly on the Desktop.
11/0 includes the same nominal chip borders/internal streets as8/0 and12/0.
All prior11/0 openings and4092 wafer VIAs remain.9/0 gaps remain continuous,
with no10/0 clearance requirement and no polarity inversion.
9/0 alignment is OPEN only at(-3,-1),(+3,+1), CLOSED at the other31 units.
Other alignment selections, labels, credits, flat text and placements persist.
The9000/0 contour is excluded from single-layer mask deliveries.
Pre-change exports: before_layer11_borders_flat_exports/.

GAP MASK9/0
Current source9/0 electrical isolation gaps are carried through CW90 rotation
and left/right mirror with no polarity inversion. All33 wafer units share the
same positive gap geometry. All electrode gaps connect through the source optical cross X centers;
no cross exclusion or10/0 clipping/clearance applies.
9/0 shares the8/0 alignment template, OPEN at(-3,-1),(+3,+1) only.
Existing alignment locations on the other four layers are unchanged. The common WAFER FLAT HERE label is included on9/0.
wafer_mask_9_0.gds is the single-layer wafer exposure, delivered as GAP.gds
on the Desktop by the named-export cell in Gen3_Wafer_MAP_FINAL.ipynb.
Other exposure layers, chip text, placements and wafer contour are unchanged.
Pre-change FINAL outputs are retained in before_layer9_wafer/.

FABRICATED FLAT REFERENCE
WAFER FLAT HERE appears as identical upright polygons on8/0,9/0,10/0,11/0,12/0.
Centered at wafer X=0; text bottom is2 mm inside/above the -Y flat.
Nominal font height2 mm; actual text bounds are recorded in wafer_flat_text.json.
Edit wafer_flat_text_height_um, wafer_flat_text_edge_offset_um and
wafer_flat_text_center_x_um in Gen3_Wafer_MAP_FINAL.ipynb, then rerun placement
and export. It is included in individual exposures and combined/uniform masks.
The9000/0 wafer/flat contour remains visual only and is excluded from exposures.
The current12/0 also includes chip borders/streets. Flat text, chip labels,
alignment selections, unit placements and all other device layers are unchanged.

SOURCE
Completed source: /Users/yiyangzhi/Desktop/ITI/Gen3_device_die_90_FINAL.ipynb
The source and prepared FINAL notebooks now include chip borders on12/0.
The current source snapshot is in build_reference/.

REPRODUCIBLE WORKFLOW
1. Run /Users/yiyangzhi/Desktop/ITI/Gen3_device_die_90_FINAL_WAFER.ipynb.
   This builds both source alignment variants and the prepared wafer units.
   It shows only the final prepared unit in KLayout.
2. Run Gen3_Wafer_MAP_FINAL.ipynb in the project folder.
   Edit open_units_by_layer in its parameter cell for per-layer selections.
   The final cell opens the full visual wafer map in KLayout.

LAYOUT AND POLARITY
152.4 mm wafer, bottom flat toward -Y; visual flat length 57.5 mm.
11 columns (-5..+5) by 3 rows (-1..+1), center at (0,0).
Nominal unit footprint and pitch 11994.9 x 24252.2 um; 33 units / 132 chips.
Preparation: CW90 rotation, then left/right mirror, then center registration.
Only8/0 and10/0 are complemented. Source9/0,11/0 and12/0 stay positive.
8/0,11/0 and12/0 include borders/streets;10/0 excludes them. No additional wafer rotation,
scaling or clipping. The approved outer 3/0 border overhang is 0.04 um/X side.
Only the requested flat-reference text is exposed outside unit footprints; no solid background is added. The contour is visual only on9000/0.

CURRENT FINAL DEVICE
8/0 optical and large input-edge cuts disabled.
10/0 optical-outline cuts disabled; remaining 10/0 features retained.
12/0 has the eight 11/0 optical outlines and four matching input slots, with
20 um inward extension, plus chip borders/streets and selected alignment.
Border = full nominal unit rectangle minus four chip interiors, matching8/0.
No circular VIAs, full monitor-square aperture or electrode-gap strips on12/0.
The regular border strips pass through the monitor location. VIAs remain on11/0.
124 complete150 um VIAs per unit / 4092 on wafer.
180 um nominal chip-ID and credit text on8/0 only; drawn in original orientation,
then transformed with the device. 132 IDs and 264 credit lines retained.

ALIGNMENT: OPEN LOCATIONS (all other units CLOSED)
8/0 : (-5,-1), (+5,+1)
10/0: (-4, 0), (+4, 0)
11/0: (-5, 0), (+5, 0)
12/0: (-4,-1), (+4,+1)
Selections are independent by layer and apply to all four chip dies in a unit.

OUTPUTS
wafer_mask.gds: combined all-device-layer wafer, without drawing guides.
wafer_mask_8_0.gds, wafer_mask_10_0.gds, wafer_mask_11_0.gds, wafer_mask_12_0.gds:
  one full-wafer exposure per selected layer, each containing only that layer.
wafer_map.gds: combined layout plus the visual-only9000/0 wafer/flat contour.
wafer_contour_visual_only.gds: standalone contour, not an exposure mask.
wafer_mask_alignment_open/closed.gds: optional uniform reference wafers.
Gen3_device_die_90_FINAL_WAFER.gds and device_unit_cell.gds: selected prepared unit.
device_source_alignment_open/closed.gds: source-polarity device variants.
device_unit_alignment_open/closed.gds: rotated/mirrored wafer-polarity unit variants.
wafer_map.png and wafer_map_<layer>_0.png: layer previews; default preview12/0.
wafer_map_positions.csv, wafer_chip_labels.csv, wafer_chip_credits.csv: coordinates.

VALIDATION
wafer_mask_validation.json and SHA256SUMS.txt identify the current files.
Integer-grid comparisons verify source geometry, transform/polarity, full arrays,
per-layer selections, optical/input12 geometry without vias, all4092 vias,
text orientation/positions, standalone exposure equality and no outside fill.
The older wafer_map_outputs and prior submission packages remain intact.
Pre-change FINAL files are retained in before_layer12_chip_borders/.
