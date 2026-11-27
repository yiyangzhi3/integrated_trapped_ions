Gen3_device_die_90_FINAL — current source-device exports

12/0: eight optical openings AND four input slots copied exactly from 11/0,
plus the selected alignment pattern. The input slots use the same coordinates,
lengths and editable edge11_extension_um (currently 20 um past the inner border).
Circular VIAs, electrode-gap strips and the monitor square remain excluded.
Control: layer12_include_input_openings=True.

10/0: optical-outline slots disabled on all four dies. Other 10/0 features retained.
Control: outline_half_width_um=0.0.

8/0: optical and large input-edge cuts disabled; original metal, electrode
isolation gaps and alignment pattern retained.
Controls: layer8_optical_openings_enabled=False; layer8_input_openings_enabled=False.

Reload the notebook and Run All to refresh KLayout and the named FINAL GDS.
Both source OPEN/CLOSED variants are provided. This copy retains its existing
source orientation/polarity and has no wafer-preparation cells. Previously
audited wafer files and submission packages remain unchanged.
