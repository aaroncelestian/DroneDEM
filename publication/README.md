# Publication draft

Working folder for a paper on the Eldorado Bar drone survey, relative elevation change, and the USGS 3DEP lidar check.

## Files

- `manuscript.md` — Draft 2
- `notes.md` — open questions, limitations, and next writing tasks
- `figures/` — maps and plots used in the draft
- `tables/` — survey summary and elevation-comparison statistics
- `make_location_map.py` — rebuilds Figure 1

## Status

Draft 2 is a working manuscript, not a submission. Aaron Celestian is the sole author. Land access was granted by the owner. Numbers come from `~/DroneDEM_runs/full` and `~/DroneDEM_runs/pilot`, plus the USGS 3DEP project report for `MT_Statewide_Phase4_B22`.

## Rebuilding the comparison numbers

The land comparison in `tables/comparison_stats.csv` uses 1 m averages of the drone DSM and DTM against `results/usgs_terrain.tif`, excluding USGS cells below 1113.70 m so the hydro-flattened lake is left out.

Rebuild the location map with:

```bash
.venv/bin/python publication/make_location_map.py
```
