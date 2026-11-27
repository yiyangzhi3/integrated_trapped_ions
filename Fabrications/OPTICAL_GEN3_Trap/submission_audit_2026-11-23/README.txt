MASK SUBMISSION AUDIT — 2026-11-23 (America/Los_Angeles)

RESULT
The notebook rebuilds, current GDS exports and selected design settings agree.
No mask, notebook or helper geometry was changed during this audit.
Fabrication sign-off remains conditional on the shop/process specifications below.

ITEMS TO CONFIRM BEFORE RELEASING
1. Layer 8/0 has 2.000 um and 2.128 um separations at the individual optical
   opening, from the existing 3 um opening outset. Eight sites per unit,
   264 sites across the wafer. All electrical isolation gaps remain 5 um.
   See review_only/layer8_2um_spacing_detail.png. Confirm 2 um spacing capability.
2. Polygon text has 224 zero-distance corner-touch markers on 8/0. These are
   confined to the font, not electrodes, VIAs or device apertures. No finite
   aperture width below 5 um was found. Confirm whether text point contacts
   are accepted/waived by the shop's DRC or need a typography cleanup.
3. The nearest nominal unit-footprint corners are 0.862898 mm inside the
   drawn wafer circle. Confirm the wafer process's edge exclusion.
4. The shop's physical chrome/clear tone and viewing-side convention were
   not supplied. Confirm these against the order. The GDS already applies
   CW90 followed by a left/right mirror. Only source layers 8/0 and 10/0
   are mathematically complemented; 11/0 and 12/0 remain positive.

FILES
checked_exposures/ contains byte-identical checked copies of the four exposure
files for layers 8/0, 10/0, 11/0 and 12/0. Each file contains only its named layer.
SHA256SUMS.txt and file_manifest.json identify every copied file exactly.
The full original output folder also contains stale backups and old reference
files; those were not substituted for these checked copies.

reference_only/wafer_mask_all_device_layers.gds is the current guide-free
combined layout, including additional original device/optical layers. Whether
those other layers are needed depends on the actual mask order/layer mapping.
reference_only/wafer_contour_visual_only.gds is a 10 um outline on 9000/0,
with the bottom flat; it is a visual reference and not an exposure layer.
review_only/ marker GDS files are diagnostic locations, NOT production masks.

VERIFIED DESIGN
- Wafer diameter: 152.4 mm. Flat toward -Y; drawn flat length 57.5 mm.
- 11 columns (-5..+5) x 3 rows (-1..+1): 33 units / 132 chip dies.
- Nominal unit pitch/size: 11994.9 x 24252.2 um; center unit at (0,0).
- No additional wafer placement rotation, scaling or clipping.
- 8/0 includes chip borders; 10/0 excludes chip borders and streets.
- 12/0 excludes only central-DC/RF gaps between the small cross X centers.
  Upper/lower segmented-DC/RF gaps remain filled through that region.
- The 12/0 gap strips are 100 um inside original 10/0 fill. No local exception.
- Identical alignment pattern on all four prepared layers, independently selected:
    8/0  OPEN at (-5,-1), (+5,+1); otherwise CLOSED.
   10/0  OPEN at (-4, 0), (+4, 0); otherwise CLOSED.
   11/0  OPEN at (-5, 0), (+5, 0); otherwise CLOSED.
   12/0  OPEN at (-4,-1), (+4,+1); otherwise CLOSED.
- VIAs: 31 per chip / 124 per unit / 4092 total, 150 um diameter.
  Complete VIA shapes lie on both original ground planes. Minimum conservative
  enclosure is 57.022 um in source8 GND and 174.959 um in source10 GND.
- Central DC: 5082.87 x 94 um; segmented widths 112/212 um, height 134 um.
  DC bonding pads 400 x 250 um; RF pad 500 x 500 um.
- Bottom pad bank: fixed left offset 6852 um, physical bottom/right clearance
  508 um, actual ground web 503 um; row/routing ground webs 56 um.
- 132 unique coordinate/chip IDs and 264 credit lines on 8/0 only; nominal
  text height 180 um, original source orientation followed by the device transform.
- No exposure fill outside unit footprints; no 9000/9001/9002 in exposure files.
- All four exposure files: one top cell, 1 nm grid, resolved hierarchy,
  unit magnification and no additional placement rotation/mirror.
- The approved physical 3/0 outline extends 0.04 um per X side beyond nominal
  footprint; this affects only the additional 3/0 layer, not the four exposure files.

This is an independent design/export audit, not a foundry-certified DRC deck.
