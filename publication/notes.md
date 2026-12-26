# Notes for the next draft

## What this paper is

A geomorphological case study: a consumer-drone elevation model of Eldorado Bar, flown without GPS elevation markers, used first for relative form and change, then checked against USGS 3DEP lidar.

The strongest claims the current data can support:

1. The photographs sample the ground at a median 2.8 cm. Local DSM vertical scatter is about 3 cm.
2. Difference maps of relief, pit form, and shoreline change do not need survey-grade absolute heights.
3. Shoreline-to-terrace transects climb 26 to 31 m and generally follow the 2022 lidar on the open slope.
4. After a smooth bias is removed, 2025 tailings volumes agree with the 2022 lidar within about 2%.
5. Against the lidar, leftover drone-minus-lidar differences are mostly decimetres, with a remaining long-wavelength warp of about 1.8 m across the full survey. That is not survey grade. It is useful for geomorphology.

## What this paper should not claim yet

- Survey-grade absolute accuracy. There are no independent checkpoints.
- That the drone map is more accurate than the lidar. It is finer, not better controlled.
- Independent validation against USGS. The same lidar was used to hold camera heights, so the comparison is partly circular. Residuals still show leftover warp, vegetation, water, and real change.
- Unpublished assay or reserve numbers. Those belong in a separate geology paper, if at all.

## Settled for this draft

- Sole author: Aaron Celestian, Natural History Museum of Los Angeles County.
- Site name: Eldorado Bar.
- Land access was granted by the owner.
- Figure 1 is the location map. Figure 6 is the four shoreline-to-uphill transects.

## Open questions

- Decide the journal. The present framing fits *Geomorphology*, *Earth Surface Processes and Landforms*, *Drones*, or *Remote Sensing*.
- Place independent checkpoints, even a handful of GNSS points, before claiming vertical accuracy.
- Repeat the comparison on the bare-ground DTM after masking pits, water, and trees more carefully.
- Explain the remaining dome or bowl in Figure 7. The full-survey bend-and-tilt is 1.8 m; the 94-photo pilot is 0.29 m.
- T2 sits a median 2.4 m below the lidar in the first 50 m, where the shoreline is steep and coverage is thin.
- Horizontal GPS residual is 0.9 m. Small pits may not sit on the same lidar cells.
- Water and the lake margin remain the weakest part of the photogrammetry. Interior holes are 6.8% of the DSM.
- Name the landowner in the acknowledgements if that is wanted.

## Figures still needed

- USGS hillshade alone, same extent as the drone DSM
- Optional: histogram split into shoreline, terrace, and pit interiors

## Numbers to keep consistent

Use the 1 m land comparison in `tables/comparison_stats.csv` in the Results, and the `check.json` values when referring to the software’s own quality report. They are close but not identical, because `check.json` uses the DTM against the reference terrain with a different sampling and a robust quadratic fit.

Ground sample distance and local DSM scatter are in Table 1 of the manuscript. The earlier 2.5 cm vertical figure is the same local-noise measurement, now reported as about 3 cm on the native 10 cm DSM.
