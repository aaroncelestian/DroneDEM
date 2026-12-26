# Consumer-drone elevations of Eldorado Bar, Montana, for geomorphological mapping

**Draft 2 — 26 December 2026**

Aaron Celestian  
Mineral Sciences, Natural History Museum of Los Angeles County, 900 Exposition Boulevard, Los Angeles, California 90007, USA

## Abstract

A consumer drone can photograph a mine, terrace, or river bar in a morning and turn those photographs into an elevation model. The scientific use of that model is often the relative change in elevation: pit depth, tailings thickness, terrace relief, and digging or dumping between dates. Those difference maps do not require survey-grade absolute heights. This paper reports a 10 September 2025 photogrammetric survey of Eldorado Bar, a sapphire and gold placer on Hauser Lake, Montana, made without GPS elevation markers on the ground.

The survey used 1,478 DJI Mini 4 Pro photographs. COLMAP placed 1,417 of them in one model with a 0.79 pixel reprojection error. OpenMVS produced a dense cloud, a 10 cm digital surface model, a 50 cm bare-ground model, and a 5 cm orthomosaic. The median ground sample distance is 2.8 cm. Local vertical scatter on the surface model is about 3 cm. Those figures describe the fineness of the drone map. Absolute accuracy against a national datum is a separate and coarser quantity.

USGS 3D Elevation Program lidar, collected in 2022 at 1 m, was found after the drone work began. It was used to hold the broad camera heights, because a block of near-nadir photographs can bend by metres with little change in pixel error. Even with that coarse public reference, and with no field elevation markers, the drone map recovers the same terrace rise, shoreline bank, and mine workings as the lidar. On land, the drone bare-ground map sits a median 0.10 m below the lidar, with a normalized median absolute deviation of 0.60 m. Shoreline-to-terrace transects climb 26 to 31 m and follow the lidar on the broad slope while adding pit walls that the 1 m DEM smooths. After a smooth bias is removed, 2025 tailings volumes agree with the 2022 lidar volumes within about 2%. A remaining long-wavelength warp of about 1.8 m across the full survey, and a 0.9 m median horizontal GPS residual, keep this product out of the survey-grade class. For geomorphological mapping of relative form and change, the drone difference maps are the useful result.

**Keywords:** structure from motion; drone DEM; difference map; Eldorado Bar; Hauser Lake; placer mining; geomorphology

## 1. Introduction

Small unoccupied aircraft now make it possible to photograph a working placer and recover its surface at centimetre scale. The resulting map can be much finer than a regional digital elevation model. Fine cells still leave survey-grade accuracy as a separate question. Consumer GPS is typically metre-level, barometric height drifts, and a large block of downward-looking photographs can dome or sag while still matching the images (James and Robson, 2014). Ground control points fix that problem, but they take time and survey equipment that a first geomorphological reconnaissance often does not have.

Many geomorphological questions do not need those absolute heights. Pit depth, ridge height, terrace relief, and the difference between two dates are relative measurements. A difference map can be useful even when the whole surface sits a few decimetres above or below a national datum, provided the local form is right. That is the standard used here. The Eldorado Bar survey was flown without GPS elevation markers. The question is whether the resulting maps are good enough for geomorphological science.

A second reference became available after the survey: airborne lidar from the USGS 3D Elevation Program. 3DEP Quality Level 2 requires a 1 m bare-earth DEM and a non-vegetated vertical RMSE of 10 cm or better (USGS, 2023). For this reach of Hauser Lake the lidar is from 2022. It is older than the photographs, coarser, and stripped of vegetation. It is still a strong check on the broad shape of the ground, and it later served as a public height reference for the camera block.

This paper is a geomorphological case study. The lidar was used in the reconstruction, so the comparison with USGS is partly circular. The residuals still show leftover warp, vegetation, water, and three years of mining change. The relative maps, the transects, and the close agreement of terrace-scale elevation change are the useful result.

## 2. Study area

Eldorado Bar is the largest of the sapphire- and gold-bearing bars along Hauser Lake, on the Missouri River northeast of Helena, Montana (Berg and Landry, 2018; Figure 1). Placer miners found sapphires there in 1865 while working gold. After Hauser Dam closed in 1911, the river became a reservoir. The lowest mapped terrace at Eldorado Bar is about 1,102 m (3,615 ft), near or below the present lake level. Higher strath terraces sit tens of metres above the lake. The gravels rest on Belt Supergroup bedrock, locally covered by younger alluvium and silt.

Land access for the 2025 survey was granted by the owner. The mapped drone surface occupies 137 ha inside a 1.86 km by 1.71 km rectangle in UTM zone 12N, about 46.736° N, 111.863° W. The landscape is a working placer: gravel ridges, pits, tracks, spoil, scattered trees, and a reservoir shoreline. Those features are exactly where a centimetre-scale drone map and a 1 m lidar DEM should disagree in informative ways.

Hauser Lake is drawn in the lidar as a hydro-flattened water surface near 1,113.6 m NAVD88. Photogrammetry is weak on water, so the lake and the wet shoreline are treated separately from the land comparison.

## 3. Data

### 3.1 Drone photographs

The photographs were taken on 10 September 2025 with a DJI Mini 4 Pro (camera model FC8482) at 4032 × 2268 pixels. File times run from 08:09 to 09:50 local time. The reconstruction used 1,478 geotagged JPEGs from several flights. Camera positions came from the onboard GPS. Heights were taken as height above takeoff plus the USGS elevation at the launch point, 1,123.4 m. After reconstruction, the median camera height was 1,205.8 m, about 82 m above launch.

No GPS ground-control or elevation markers were surveyed. Horizontal position therefore rests on the drone GPS. In the finished model the median horizontal residual between the solved cameras and the input GPS is 0.9 m.

The median flying height above the mapped surface is 80.6 m (10th to 90th percentile, 67.5 to 90.8 m). With the stored focal length of 2894 pixels, the median ground sample distance is 2.8 cm (2.3 to 3.1 cm). That is the horizontal sampling of the photographs. The orthomosaic was later gridded at 5 cm and the surface model at 10 cm, both coarser than the native photograph sampling.

### 3.2 USGS 3DEP lidar

The public elevation reference is the USGS 3DEP bare-earth DEM for work unit `MT_StatewideP4_4_B22`, part of project `MT_Statewide_Phase4_B22`. USGS lists this work unit as Quality Level 2, collected from 30 July to 16 September 2022, with a 1 m hydro-flattened DEM in NAVD88 using GEOID18. The planned acquisition density was 2 points m⁻². The contractor report for work unit 300218 gives a flight-line relative vertical RMSE of 3.5 cm.

USGS tested the statewide project against independent checkpoints. On the bare-earth DEM the non-vegetated vertical RMSE is 5.60 cm, against a 10 cm requirement. The tested vegetated accuracy at the 95th percentile is 25.4 cm. Those numbers describe the lidar. They are the reason the lidar can serve as a broad check even though its cells are much larger than the drone surface.

The DEM used here was retrieved from The National Map 3DEP elevation service and stored on the survey grid as `usgs_terrain.tif`, with 1 m cells in EPSG:32612. Elevations on that extract range from 1,113.56 m on the lake to 1,195.53 m on the higher ground inland of the mapped drone surface.

An older 2012 Helena lidar also intersects this area, but it does not meet current 3DEP specifications. The 2022 QL2 surface is the appropriate public reference. No USGS or other surveyed elevation markers were placed on the ground for this study.

## 4. Methods

### 4.1 Photogrammetric reconstruction

Photographs were reconstructed with COLMAP for camera positions and OpenMVS for the dense cloud (Schönberger and Frahm, 2016). Features were extracted from images resized to 3,200 pixels on the long side, with at most 8,192 features per photograph. Matching used spatial neighbours within 120 m, up to 40 neighbours.

The Mini 4 Pro lens was held fixed. Focal length and distortion trade off against flying height and terrain shape when the photographs look nearly straight down. A free lens can lower the pixel error while bending the ground. The stored calibration at this image size is fx = fy = 2894 pixels, k1 = 0.0936, k2 = −0.095. Those values were chosen so that the ground sits at the USGS height and the pilot block shows no dome against the lidar.

### 4.2 Holding camera heights to the public lidar

The barometer drifts by metres, and a large nadir block can bend by tens of metres with little effect on pixel error. The photographs do measure height above ground well. After the cameras were placed, the smooth part of the gap between the sparse model and the lidar was removed. Each camera was then tied to lidar ground plus its measured height above ground, and the model was adjusted again. One height correction per camera leaves detail smaller than a photograph’s footprint to the photographs.

On the full survey the first terrain round found a median camera-to-lidar gap of 2.5 m, with a 95th percentile of 17.5 m. After two further rounds the median gap was 0.41 m.

This step used a public 1 m DEM. Field elevation markers were not placed. The later drone-minus-lidar comparison is therefore a check on leftover error after that broad tie. The lidar set the broad height and tilt. Local form, pit walls, and relative change still come from the photographs.

### 4.3 Elevation models and orthomosaic

The dense cloud was gridded at 10 cm. The digital surface model (DSM) keeps the highest consistent surface: gravel, spoil, vegetation, and structures. Spikes and small isolated patches were removed, and holes up to about 1 m were filled. The bare-ground model (DTM) was built at 50 cm by progressive morphological opening, which removes objects narrower than about 24 m that rise faster than a 0.25 slope.

Gaps remaining in the DSM and DTM were filled by interpolating the difference from the lidar and adding that difference back to the lidar. That keeps banks and slopes inside a gap. Filled DSM cells are flagged. On the full survey, 6.8% of the DSM interior was originally holes; after filling, estimated cells are about 4.6% of the filled raster. Unfilled files remain the measured surfaces.

The orthomosaic was made at 5 cm by projecting each ground pixel into the photograph that saw it most nearly overhead.

A 94-photograph pilot block near the survey centre was processed with the same steps before the full survey. It is used here as a smaller, better-conditioned check.

Local vertical scatter was measured on the native 10 cm DSM as the normalized median absolute deviation of residuals from a local median. In a 1.5 m window the NMAD is 3.0 cm. On ground with slope at most 0.05, a 2.5 m window gives 3.2 cm. Those values are the practical vertical resolution of the surface model. They are not the absolute accuracy against a national datum.

### 4.4 Comparison with the lidar

The drone DSM and DTM were averaged to 1 m and subtracted from the lidar on the same grid. Lake cells, defined as USGS elevations below 1,113.70 m, were left out of the land statistics. Reported values are the median difference, the normalized median absolute deviation (NMAD), RMSE, and the fractions of cells within 0.5 m and 1 m.

A robust quadratic surface was also fitted to DTM-minus-lidar, matching the reconstruction check. That fit reports leftover bend and tilt after the median offset is removed.

Landforms were compared visually on slope-removed relief maps. Height relative to a local 60 m trend was coloured so that channels, pits, and ridges stand out. Features present in both the drone map and the lidar are unlikely to be processing artefacts.

Four transects were drawn from the USGS shoreline inland, at right angles to the local shore, to the uphill edge of the mapped drone surface. Each profile compares the drone surface with the lidar. Shoreline tailings were outlined in four zones. Drone volumes were computed after removing a smooth drone-minus-lidar bias, because the drone heights sag toward the lake. The same volumes from the 2022 lidar serve as a check, and the difference is a first estimate of change.

## 5. Results

### 5.1 Reconstruction quality

COLMAP placed 1,417 of 1,478 photographs (95.9%) in one model. The reprojection error is 0.79 pixels. Sixty-one photographs were left out, mostly from short runs with weak overlap. Coverage is uneven: the lake margin and some pit interiors are seen by only two or three photographs, while the circular workings in the southeast are seen by ten or more (Figure 4).

The DSM spans about 1,111.5 to 1,142.2 m between the 1st and 99th percentiles. The orthomosaic shows the lake, gravel plant, roads, pits, and two large spiral or circular excavations (Figure 2). The DSM hillshade shows the same workings as topography (Figure 3).

The pilot block placed all 94 photographs, with a 0.69 pixel error. Against the lidar its DTM has a median offset of −0.03 m, a spread of 0.12 m, and a bend-and-tilt of 0.29 m. The full survey is harder.

### 5.2 Local resolution and relative form

The photographs sample the ground at about 2.8 cm. The DSM records local height scatter of about 3 cm. Pit walls, narrow ridges, and fresh cuts that occupy only a few lidar cells are therefore several cells wide on the drone map. That local fineness is what the difference maps and relief maps use.

The two relief maps show the same landforms (Figure 5). Terrace edges, the lakeshore bank, and the large circular workings appear in both the drone bare-ground map and the lidar. The drone map is sharper. Pit walls, small dumps, and track cuts are clearer at 50 cm. The lidar is smoother, more complete at the survey edges, and free of the photogrammetric holes over water.

Four shoreline-to-uphill transects show the same relation in profile (Figure 6). T1, T3, and T4 follow the lidar closely. Median drone-minus-USGS offsets on measured cells are +0.41 m, +0.03 m, and −0.03 m. Each line climbs from the lake near 1,113 m to the terrace near 1,142 to 1,144 m, a rise of 26 to 29 m. T2 climbs 31 m, with a median offset of −0.24 m, but the first 50 m sit a median 2.4 m below the lidar where the shoreline is steep and coverage is thin. Grey bands mark estimated gap fills. The drone surface adds the short, steep pit walls that the 1 m lidar flattens.

Those transects are elevation-change measurements across the bar. They do not require the absolute datum to be survey grade. A 26 to 31 m terrace rise, recovered without field elevation markers, is the geomorphological result.

### 5.3 Agreement with the lidar

On land, the drone DTM is a median 0.10 m below the lidar (Table 2, Figure 10). The NMAD is 0.60 m and the RMSE is 0.76 m. Fifty-seven percent of land cells lie within 0.5 m of the lidar, and 87% lie within 1 m. The drone DSM is closer in the median, −0.02 m, because vegetation and spoil sit above the bare-earth lidar. Its NMAD is 0.62 m.

Where the DSM and DTM differ by more than 0.5 m, the DSM is a median 1.05 m above the lidar. That is the expected signature of trees and tall spoil. Those cells are only about 1% of the mapped land, so they do not dominate the histograms. They do matter for any volume or change estimate that uses the DSM.

The reconstruction check, which uses the unfilled DTM and a robust fit, reports a median of −0.13 m, a spread of 0.64 m, and a bend-and-tilt of 1.8 m. About 2.6% of compared cells lie more than 2 m from the median. Figure 7 shows the spatial pattern: the drone DTM is high through the middle of the survey and low along parts of the lake margin and the western pits. That long-wavelength error is the main remaining defect. It is large compared with the 3 cm local scatter, and it is why the product is reported here as a geomorphological map. It is still small compared with the tens of metres of terrace relief on Eldorado Bar.

### 5.4 What the finer map adds

The drone survey does not replace the lidar. It adds three things the 1 m bare-earth DEM cannot give.

First, horizontal detail. Pit walls, narrow ridges, and fresh cuts are several cells wide on the 10 cm DSM and often only one or two cells wide on the lidar.

Second, the present surface. The lidar is a 2022 bare-earth map. The photographs are from September 2025 and record the surface as it stood then, including vegetation (Figure 9).

Third, change. Difference maps of this kind measure relative elevation. After a smooth bias was removed, shoreline tailings volumes from the drone and from the lidar are close: 650,000 m³ above water from the drone, 661,000 m³ from the lidar, over 20 ha (Figure 8, Table 3). The zone totals differ by about 2%. Inside the zones, the drone surface is locally higher or lower than the 2022 lidar by amounts that exceed the leftover noise. Those patches are the candidate record of digging and dumping between the two dates. They still need field checking. Vegetation, water, and the remaining drone warp can mimic change.

## 6. Discussion

### 6.1 Difference maps and true elevation change

The difference maps are the strongest product of this survey. Slope-removed relief, shoreline transects, and tailings change all depend on relative height. A pit that is 4 m deep on the drone map is still 4 m deep if the whole block sits 0.1 m below the lidar. That is why the maps remain useful without GPS elevation markers.

The true elevation changes are also quite good. The four transects recover the same shoreline-to-terrace climb as the 2022 lidar, generally within a few decimetres on the open slope. Tailings volumes agree within about 2% after a smooth bias is removed. Those results were obtained with consumer GPS, no field elevation markers, and later a public 1 m lidar DEM as a broad height reference. They would not pass a cadastral or engineering survey specification. They are good enough to map placer landforms and to flag three years of digging and dumping.

### 6.2 The lidar was worth finding

A local drone survey in Montana should still start by asking The National Map for 3DEP lidar. For Eldorado Bar the answer is a 2022 QL2 DEM with centimetre-level tested accuracy on open ground. That product was easy to miss if one only looked for a named local survey. Once found, it held the broad drone heights, filled photogrammetric holes, and showed where the drone block was still warped.

The lidar remains a complementary product. It is three years older, much coarser, and hydro-flattened on the lake. It also removes the vegetation and structures that a mine inspection may care about. The two maps answer different questions. The lidar is the better broad height reference. The drone map is the better picture of the present surface and of local change.

### 6.3 Finer cells, weaker control

The drone DSM has 10 cm cells, and the photographs sample the ground at about 2.8 cm. The lidar DEM has 1 m cells. That ratio is the reason the drone relief looks sharper. Absolute accuracy is a separate test. The lidar project was checked against surveyed points and meets a 10 cm RMSE specification. The drone survey has no such checkpoint test. Its horizontal GPS residual is 0.9 m, and its leftover bend across the full block is 1.8 m. A 5 cm pit depth read as an absolute elevation would be false precision. A 5 cm pit depth read as a local difference on a well-covered patch is closer to the 3 cm vertical scatter of the surface model, still with the caution that seams and weak overlap can add error.

The pilot block shows what the same workflow can do on a smaller, better-covered patch: 0.12 m spread against the lidar. The full survey is a mosaic of flights with uneven overlap, a long shoreline, and water. Those conditions produce the larger residuals.

### 6.4 Independence and remaining error

Because the lidar was used to tie camera heights, a small median offset is expected. The useful diagnostics are the spread, the spatial pattern, and the features that appear in only one map. The bowl-and-dome pattern in Figure 7 is leftover reconstruction error, probably from lens model, flight geometry, and weak shoreline texture acting together.

Water remains the hardest surface. Photogrammetry needs texture. The lake has little. The lidar’s flat lake level is the better water product. Any volume that includes the shoreline should use the lidar water mask.

### 6.5 Change detection

Differencing a 2025 drone DSM and a 2022 lidar DEM is attractive on a working placer. It is also easy to over-interpret. Real change, vegetation growth, GPS shift, and reconstruction warp all appear as height differences. The tailings comparison therefore removed a smooth bias first and treated the lidar volumes as a geomorphological check. The close zone totals are reassuring. The local raised and lowered patches in Figure 8 are hypotheses for field inspection.

### 6.6 What would make the next survey stronger

A handful of GNSS checkpoints, kept out of the reconstruction, would turn this case study into an accuracy assessment. Oblique photographs, or a second flight with a different look direction, would reduce the dome. A surveyed lake level would help the shoreline. Until then, the honest product is a high-resolution drone map of relative form, with local scatter of a few centimetres, residuals of several decimetres against 3DEP lidar, and a remaining metre-scale warp. That product is a practical geomorphological map.

## 7. Conclusions

A Mini 4 Pro survey of Eldorado Bar, flown without GPS elevation markers, recovered the placer at a median ground sample distance of 2.8 cm and a local vertical scatter of about 3 cm. Difference maps of relief, pit form, and shoreline change do not need survey-grade absolute heights. They need the relative surface, and that surface is clear. Shoreline-to-terrace transects climb 26 to 31 m and follow the 2022 USGS lidar on the broad slope. Tailings volumes agree with the lidar within about 2% after a smooth bias is removed. Against that lidar, the drone bare-ground map sits within a few decimetres over most of the land. Absolute accuracy remains coarser than the cell size. Without ground control the survey still carries a 0.9 m horizontal GPS residual and a 1.8 m long-wavelength warp across the full survey. The useful combination is the drone for present, fine-scale surface form and relative change, and the public lidar as a broad check. For geomorphological science at Eldorado Bar, that combination is already informative.

## Acknowledgements

Land access at Eldorado Bar was granted by the owner. USGS 3DEP lidar and basemaps are public products of The National Map.

## Data and code

Drone reconstruction products are in `~/DroneDEM_runs/full`. The processing code is the DroneDEM suite. USGS 3DEP data are public from The National Map. Comparison statistics for this draft are in `publication/tables/`.

## References

Berg, R.B., Landry, M.T., 2018. Sapphire deposits along the Missouri River near Helena, Montana. Montana Bureau of Mines and Geology Bulletin 136, 52 p.

James, M.R., Robson, S., 2014. Mitigating systematic error in topographic models derived from UAV and ground-based image networks. Earth Surface Processes and Landforms 39, 1413–1420.

Schönberger, J.L., Frahm, J.-M., 2016. Structure-from-motion revisited. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 4104–4113.

USGS, 2023. Lidar Base Specification, quality levels and vertical accuracy requirements for 3DEP. U.S. Geological Survey.

USGS, 2024. MT_Statewide_Phase4_B22 project report: vertical accuracy of the lidar point cloud and bare-earth DEM. The National Map staged metadata.

USGS, 2024. 3DEPElevation ImageServer, The National Map. Bare-earth DEM mosaic, including 1 m lidar where available.

[OpenMVS citation to be completed.]

[COLMAP / additional SfM review citations to be added as needed.]

## Tables

**Table 1.** Photograph sampling and local vertical scatter of the drone surface. Ground sample distance is flying height above the mapped surface divided by the stored focal length of 2894 pixels. Vertical scatter is the NMAD of DSM residuals from a local median on the native 10 cm grid.

| Quantity | Value |
|---|---:|
| Median flying height above surface | 80.6 m |
| Median ground sample distance | 2.8 cm |
| Ground sample distance, 10th–90th percentile | 2.3–3.1 cm |
| DSM local NMAD, 1.5 m window | 3.0 cm |
| DSM local NMAD, 2.5 m window, slope ≤ 0.05 | 3.2 cm |
| DSM cell size | 10 cm |
| Orthomosaic cell size | 5 cm |

**Table 2.** Drone elevation minus USGS lidar on land, after averaging the drone maps to 1 m. Lake cells below 1,113.70 m are excluded.

| Comparison | Median (m) | NMAD (m) | RMSE (m) | Within 0.5 m | Within 1 m |
|---|---:|---:|---:|---:|---:|
| Bare ground minus USGS | −0.10 | 0.60 | 0.76 | 57% | 87% |
| Surface minus USGS | −0.02 | 0.62 | 0.81 | 57% | 86% |
| Surface minus USGS, vegetated cells | +1.05 | 1.80 | 2.89 | 20% | 41% |

**Table 3.** Shoreline tailings volumes above the lake level. Drone volumes use the 2025 surface after a smooth bias to the lidar was removed. Lidar volumes use the 2022 DEM.

| Zone | Area (ha) | Drone (m³) | Lidar (m³) |
|---|---:|---:|---:|
| North ridges | 4.34 | 108,300 | 106,500 |
| Diggings | 5.43 | 165,000 | 173,600 |
| South piles | 8.57 | 320,200 | 324,400 |
| Southeast strip | 1.63 | 56,000 | 56,600 |
| Total | 19.97 | 649,600 | 661,100 |

## Figure captions

**Figure 1.** Location of Eldorado Bar on Hauser Lake, northeast of Helena, Montana. The lower panel shows the 10 September 2025 drone survey on NAIP imagery. `figures/fig01_location.png`

**Figure 2.** Orthomosaic of the 10 September 2025 survey, 5 cm. `figures/fig02_orthomosaic.png`

**Figure 3.** Drone DSM hillshade with elevation tint. Red outlines mark gaps that were filled. `figures/fig03_dsm_hillshade.png`

**Figure 4.** Number of solved photographs seeing each part of the survey. `figures/fig04_coverage.png`

**Figure 5.** Slope-removed relief of the drone bare-ground map and the USGS lidar, same colour scale. Landforms present in both maps are unlikely to be processing artefacts. `figures/fig05_drone_vs_usgs_relief.png`

**Figure 6.** Four transects from the Hauser Lake shoreline to the uphill edge of the mapped surface. The drone surface follows the lidar on the broad terrace rise and adds the pit walls. Grey bands are estimated gap fills. `figures/fig06_transects.png`

**Figure 7.** Drone bare-ground elevation minus USGS lidar. A broad high in the centre and lows along parts of the shoreline are leftover reconstruction warp. `figures/fig07_dtm_minus_usgs.png`

**Figure 8.** Shoreline tailings: mapped zones, height above the lake, and change since the 2022 lidar. `figures/fig08_tailings_change.png`

**Figure 9.** Slope-removed relief of the drone surface, including vegetation, beside the USGS lidar. `figures/fig09_surface_vs_usgs_relief.png`

**Figure 10.** Histograms of drone-minus-lidar elevation on land. `figures/fig10_difference_histograms.png`
