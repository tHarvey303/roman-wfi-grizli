# Additional bright G150 fields

[Exposure manifest](cross_fields.csv) · [Gaia and 2MASS inputs](cross_fields_stars.csv) · [Projection and sample checks](select_cross_fields.py)

The 38 public Roman L2 detector images span 17 detectors. A primary denotes the star used to select the image. Some images contain several bright systems.

| Sample | Programs | Images | Distinct primary stars | Estimated primary H | H < 7 |
|---|---|---:|---:|---:|---:|
| train | 1012, 1013, 1014 | 18 | 18 | 4.20–7.94 | 5 |
| repeat | 1013, 1014 | 8 | 8 from train | 4.20–7.58 | 3 |
| test | 1048 | 12 | 12 | 4.86–7.85 | 9 |

**Keep repeats with their training stars.** The 26 calibration images include 231 distinct Gaia IDs and the 12 evaluation images include 255, with no shared IDs across the two sets. The 12 evaluation images come from five observations. Stars can reappear as secondary contributors on adjacent detectors or other visits within a set. Account for these correlations when aggregating results.

None of the 30 primaries occurs in the earlier response, halo or bright training manifests, the front holdout or the bright validation manifest. Two appear in wider input catalogues for earlier work. Gaia 1441086292314403072 is in [the front catalogue](cross_front_stars.csv) and 2161669997993738752 is in [the response validation catalogue](cross_response_validation_stars.csv).

## Selection and coverage

We sampled public WFI01 grism headers from exposure 0001 in each of the four programs and projected candidate stars onto all 18 detectors with GDPS. Candidates had G < 12.5 and estimated H < 8. We prioritized H to 0.01 mag, then proximity to detector coordinates (2044, 1720), scaling x and y by 1500 and 1430 pixels respectively. We required unique files and primary stars, allowing partly clipped order-zero anchors between x = −300 and 4350 and y = −370 and 4100. For the 12 program 1048 targets the limits were x = 0 to 4000 and y = −350 to 3800. For the first eight available repeats we required a different detector or displacement exceeding 900 pixels. The files and primary IDs were fixed before opening the science planes.

For each selected detector we propagated local Gaia DR4 positions to the exposure epoch and kept G < 14 sources within a 3200-pixel margin on all four sides. We kept stars without proper motions at their catalogue positions for G < 12. Fourteen lack motions, including primaries 1686657919410314496 and 2257765149600841344. For 2MASS we searched the IRSA point source catalogue down to H = 12.5, matched at epoch 2000 within 1 arcsecond and required quality AAA, flags 000 and no competing Gaia star within 2 arcseconds of the infrared source. The [continuum model](../src/roman_wfi_grizli/cross_order_sed.py) uses the Gaia colour estimate where infrared photometry is unreliable. Five of the 30 primaries use this fallback. The brightest has estimated H = 4.20 and an unreliable 2MASS measurement.

**One coverage correction followed visual inspection.** An unpredicted second saturated source in `r0104801005001001001_0001_wfi12_grism_cal.asdf` exposed a gap at the edge of the original 1.48° search around (272.95°, 65.6°). We added a 0.76° cone centred at (271.4°, 66.9°), applying the same catalogue cuts. The 11 additional Gaia entries include 2257922963877923712, matched to 2MASS 18051118+6656438 with H = 5.023. Its predicted order-zero position is (1238, 1131). The selected H = 7.139 primary and the other 37 fields were unchanged. The evaluation set is disjoint from calibration, but this field has had catalogue quality control informed by the image. The audit now checks all four padded corners of every exposure against the catalogue search cones. This checks geographic coverage only. Incomplete source catalogues, unresolved blends and uncertain motions can still leave residuals.

## Reproduce the sample checks

Use the L2 filenames and byte counts in the manifest. Each file is available under `https://stpubdata.s3.amazonaws.com/roman/public/PROGRAM/L2/FILENAME` with the four-digit program number. Place files directly in `$ROOT` or under `$ROOT/PROGRAM/L2/`. Run from the checkout with the package installed.

```bash
python -m calibration.select_cross_fields "$ROOT" --saturation -o placements.csv
```

The audit checks file sizes, source separation, primary H estimates and detector projections. Omitting `--saturation` skips reading the DQ arrays. All detector coordinates are zero-based and `x0,y0` and `x1,y1` refer to the order-zero and first-order anchors at 1.50 µm. Field angles `fx,fy` are in degrees. The `h` column records the model estimate while `h_m` gives the accepted catalogue value where available. The `nbright` column counts projected sources brighter than 0.34 Jy at 1.662 µm in each file. The output includes all 60 such placements, with 38 distinct source IDs.

`sat_core` counts DQ pixels flagged SATURATED in the template window |u| < 200 and −250 < v < 2350 around each source. Counts include overlapping objects and depend on where the window crosses detector boundaries. For example, the H = 4.20 calibration star has 44,083 and 45,196 saturated pixels in the two placements. The H = 5.023 companion in WFI12 has 54,146. Saturation can extend onto the fronts, so a small residual on valid pixels says little about those masked regions.

To find bright placements in other local G150 images, supply a Gaia catalogue with full padded coverage and optional matched `j_m,h_m,k_m` columns. The frozen catalogue here covers only the listed fields.

```bash
python -m calibration.select_cross_fields --discover --catalogue gaia.csv \
  /path/to/*_grism_cal.asdf -o candidates.csv
```

See the [Gaia and 2MASS acknowledgements](CROSS_RESPONSE.md#reproduction).
