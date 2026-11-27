Gen3_device_die_90_FINAL — current source-device exports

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

9/0: fill electrical isolation gaps in current8/0 on all four dies.
All electrical gaps, including central DC/RF segments between individual-beam
cross X centers, are filled continuously. Cross exclusion is disabled.
There is no10/0 clearance requirement or clipping to its fill.
9/0 has no additional alignment/VIA/border apertures and is the same in the
source OPEN/CLOSED variants. All existing layers are unchanged.
Source-device and FINAL wafer exports now include9/0 with positive polarity.

12/0: eight optical openings AND four input slots copied exactly from 11/0,
plus chip borders/streets and the selected alignment pattern. The input slots use the same coordinates,
lengths and editable edge11_extension_um (currently 20 um past the inner border).
Circular VIAs, electrode-gap strips and the full monitor-square aperture remain excluded.
The regular chip-border strips pass through the monitor location.
Controls: layer12_include_input_openings=True; layer12_include_chip_borders=True.
Border = full nominal unit rectangle minus four die interiors, as on wafer8/0.
Nominal wafer-unit size is controlled by layer12_wafer_unit_size_um.

10/0: optical-outline slots disabled on all four dies. Other 10/0 features retained.
Control: outline_half_width_um=0.0.

8/0: optical and large input-edge cuts disabled; original metal, electrode
isolation gaps and alignment pattern retained.
Controls: layer8_optical_openings_enabled=False; layer8_input_openings_enabled=False.

Reload the notebook and Run All to refresh KLayout and the named FINAL GDS.
Both source OPEN/CLOSED variants are provided. This copy retains its existing
source orientation/polarity and has no wafer-preparation cells. The preceding12/0 border revision was propagated to the FINAL wafer exports;
the new9/0 layer is currently in the source-device notebook/exports only.
Older wafer_map_outputs and prior submission packages remain unchanged.
