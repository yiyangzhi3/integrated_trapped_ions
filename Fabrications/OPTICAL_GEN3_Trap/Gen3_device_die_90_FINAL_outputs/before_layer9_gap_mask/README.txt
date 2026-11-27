Gen3_device_die_90_FINAL — current source-device exports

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
source orientation/polarity and has no wafer-preparation cells. Current FINAL wafer exports were regenerated with the same12/0 borders.
Older wafer_map_outputs and prior submission packages remain unchanged.
