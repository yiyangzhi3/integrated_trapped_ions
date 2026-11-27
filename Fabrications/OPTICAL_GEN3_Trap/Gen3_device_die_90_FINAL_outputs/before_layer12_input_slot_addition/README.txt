Gen3_device_die_90_FINAL — current source-device exports

10/0: optical-outline slots are removed in both optical regions on all four dies.
All other 10/0 openings and ground geometry are retained.
Control: outline_half_width_um=0.0 (2.5 restores the original 5 um slots).

12/0: the eight global/individual optical openings copied exactly from 11/0,
plus the selected alignment pattern. No circular VIAs, electrode-gap strips,
input-border strips or monitor square are copied to 12/0.

8/0: optical openings and large input-edge openings are disabled on all four dies;
original metal and electrical isolation gaps are retained. Alignment openings remain.
Controls: layer8_optical_openings_enabled=False; layer8_input_openings_enabled=False.

Reload the notebook and Run All to display the changed device in KLayout.
The final cell refreshes Gen3_device_die_90_FINAL.gds for the selected OPEN/CLOSED mode.
Both source variants are also provided. The existing source orientation and polarity
are retained; this notebook has no wafer-preparation cells. Previous audited wafer
files and submission packages are unchanged.
