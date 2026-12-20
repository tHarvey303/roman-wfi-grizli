# G150 light above and below bright-star bows

This report covers the earlier wide-wing calibration. See [the current model and validation](CROSS_SHAPE.md) for the field-dependent inner wings, ridge fits and diffuse sky.

[Run on one exposure](../README.md#model-bright-star-cross-orders) · [Measurements](cross_bright_metrics.csv) · [Injection tests](cross_bright_injections.csv) · [Rebuild the profile](build_cross_bright.py)

The [earlier fit](CROSS_FRONTS.md) left a broad pedestal and diagonal wings extending more than 2,000 pixels below some stars. It also left a bright interior where the bow calibration tapered away from the stellar spectrum. The current G150 photometric model extends the prediction in both directions. The hybrid fit uses nearby columns to adjust the broad light and sharpen displaced edges.

![Original, new model, earlier residual and new residual for the six reported examples](../examples/cross_orders/bright.jpg)

Each row shows one full detector. All panels use the same asinh stretch from −0.28 to +2.10 DN/s above sky. The display uses 4 × 4 pixel medians and a light Gaussian smoothing. Dark blue indicates invalid data. The numbers at left are measured on columns excluded from separate fits. The FITS products have the native sampling.

## What changed in the six examples

For each frame we measured the 90th percentile of the absolute sky-subtracted rate on withheld cells, 60–700 pixels from the spectrum. Smaller values indicate less light left in the wings. Units are DN/s per pixel. The previous column uses the earlier two-pixel fit including the order-two halo, even for images first viewed with the older four-pixel correction.

| Program | Detector | H estimate | Previous fit | New prediction alone | New fit |
|---|---|---:|---:|---:|---:|
| 1061 | WFI04 | 6.22 | 0.599 | 0.341 | 0.108 |
| 1033 | WFI09 | 6.25 | 0.406 | 0.315 | 0.112 |
| 1061 | WFI03 | 6.62 | 0.243 | 0.188 | 0.085 |
| 1061 | WFI02 | 6.76 | 0.536 | 0.355 | 0.132 |
| 1033 | WFI08 | 6.79 | 0.574 | 0.272 | 0.126 |
| 1033 | WFI04 | 6.45 | 0.444 | 0.263 | 0.120 |

On program 1033 WFI08 two Gaia sources have order-zero anchors about 33 pixels apart. Their H estimates of 6.79 and 8.48 both come from Gaia colour. Below the bow the residual fell from 0.236 to 0.046. On program 1033 WFI04 it fell from 0.392 to 0.126 below the bow and from 0.142 to 0.052 above the upper component. The sharp leading front on this WFI04 improved less, from 0.344 to 0.325. The close spacing of dark and bright ridges around the core is still visible.

On program 1061 WFI03 the omitted lower-left star was also a catalogue problem. Gaia 4735971415513747328 has H = 8.737 and no measured proper motion in the input table. Admitting the source restored its ordinary bow prediction. An additional program 1033 WFI03 case contains a missing-motion H = 6.818 source with the bow anchor 949 pixels below the detector. These changes include the effect of improved source selection.

## How the extension works

1. **Keep the stellar prediction independent of science pixels.** Use the [photometric response](CROSS_RESPONSE.md) and [order-two halo](CROSS_FRONTS.md). For G < 12 sources with missing proper motion, use the catalogue position and retain its reference epoch. The FITS table flags these with `pm_missing`. A fast-moving star can be misplaced. Astrometric registration still requires measured proper motions.
2. **Estimate the broad response per Jy at H.** We used [193 measurements of 29 stars](cross_bright_training.csv) with 6.409 ≤ H < 9.3 on 128 detector images from programs 1042 and 1088. The builder masks bad data, estimates the sky, filters out narrow traces and folds the two sides in the existing GDPS order-zero and order-one frame. It combines 377 usable half-images with robust weights. The 16-pixel grid extends from −3904 to +5408 along the frame. The inner 32 pixels use the adjacent diffuse profile. We taper low-coverage regions and downweight the blurred edges of the bows.
3. **Fill the missing light.** The [projector](../src/roman_wfi_grizli/cross_order_bright.py) scales the profile by the stellar continuum at 1.662 µm. A faint tapered envelope continues the profile where coverage is sparse. The extension turns on gradually from 0.34 to 0.86 Jy (about H = 8.7 to 7.7). We add only a smoothed positive excess over the existing prediction to limit double counting. The same operation applies to the aligned hybrid model. The packaged `g150_cross_bright_v1.npz` is recorded in `BRIGHTRF`, and `used_wide` flags contributing stars. A valid two-anchor frame is needed. If only order two is projectable, its separate halo still applies.
4. **Fit remaining structure in hybrid mode.** Estimate local [front tangents](../src/roman_wfi_grizli/cross_order_fronts.py) on 2 × 2 pixels. Use columns 12–18 native pixels away on bright fronts and 16–24 elsewhere. Near a bright axis also estimate the absolute light from columns 14–18 pixels away. This helps where the original optical prediction is very low. Then fit smooth residuals on the 4 × 4 grid with three progressively narrower Gaussian kernels, excluding the target and four neighbouring cells on either side in X. Downweight outliers, exclude the innermost 18 pixels from that smooth fit, bound its amplitude by the stellar prediction and keep the final rate nonnegative. The estimated sky is a nuisance term and stays in the corrected exposure.

The wide profile is an empirical measurement of combined light. The broadband exposures do not establish which features arise from higher diffraction orders, scatter or another source. The brightest two targets are slightly brighter than the stars used to build the profile. The fit can leave structure near saturated spectra, stripes near erroneous positions and residual light beyond the available projection. It does not repair bad pixels or update ERR, DQ or ABSFLUX.

## Validation

The [sample](cross_bright_validation.csv) contains the six development examples and twelve additional detector placements. There are ten distinct target stars. Eight additional frames repeat stars in program 1061. No target ID appears in the wide, bow-response or halo training lists. The fields are correlated and the six development frames informed the method.

The validation excludes zero-based columns with X modulo 64 between 16 and 23 inclusive, throughout both fits. Cells are 8 × 8 medians requiring at least 48 good pixels. We estimate a single common sky from unhidden, faint pixels in the original L2. Each row below gives the median of the per-frame metrics. All values are DN/s per pixel. The main region uses 60 < |u| < 700 and −3000 < v < 4300 in the normalized stellar frame. The upper and lower tests require at least 50 cells.

| Metric | Frames | Original | Previous fit | Prediction alone | Revised fit |
|---|---:|---:|---:|---:|---:|
| Absolute residual, 90th percentile, reported examples | 6 | 2.318 | 0.490 | 0.294 | 0.116 |
| Same measure, additional examples | 12 | 1.241 | 0.461 | 0.187 | 0.085 |
| Same measure, all | 18 | 1.589 | 0.481 | 0.232 | 0.106 |
| Below, v < −250 | 15 | 0.236 | 0.234 | 0.103 | 0.056 |
| Above, v > 2200 | 11 | 0.523 | 0.240 | 0.129 | 0.071 |
| Inner wings, 60 < abs(u) < 170 and 0 < v < 2000 | 17 | 3.311 | 1.901 | 0.506 | 0.367 |
| Absolute same-column change across 96 pixels, 90th percentile | 18 | 0.455 | 0.176 | 0.156 | 0.105 |
| Sharp front, 95th percentile across 24 pixels | 16 | 1.654 | 0.294 | 0.794 | 0.233 |
| Dark trough, 2nd percentile relative to both sides | 16 | −0.950 | −0.265 | −0.715 | −0.219 |

The main residual and the sky-independent 96-pixel difference fell on all 18 frames. The front and trough improved in 15 of 16 measurable cases. The clipped WFI03 front in `r0106101001001002001_0006` worsened from 0.054 to 0.058, with a trough changing from −0.030 to −0.039. Only 18 front pairs were visible there. Two other frames had no front on the detector. The metrics include unrelated spectra, sky gradients and noise. A percentage change in a residual statistic does not measure a percentage of the total contaminating flux.

## Protect science targets

**Exclude the entire science trace during fitting**, particularly near bright stars. Use a same-size nonzero FITS mask via `--mask` or a boolean array via `mask=`. The fit predicts into masked regions. Inspect the remaining structured light. Masking prevents the target from influencing the fitted correction but leaves uncertainty about the foreground under the target. For a fully catalogue-driven estimate use `--method predict`. For the alignment and gains without local refinements use `--method hybrid --fixed-shape`.

We [injected 446 narrow spectra](cross_bright_injections.csv) at the fronts and in the extended wings. Each has a Gaussian transverse profile with σ = 1.2 pixels and tilt 0.012 pixel per row. We fit the difference of two reductions with identical detector noise, using the known profile and a free background per row. The 0.25 DN/s continuum and 1.5 DN/s peak line are measured independently.

| Absolute fractional change | Median | 95th percentile | Maximum |
|---|---:|---:|---:|
| Continuum | 0.124% | 0.828% | 4.795% |
| Line amplitude | 0.042% | 0.484% | 5.119% |

With each 21 × 351 pixel footprint masked in both fits, the two model arrays agreed exactly on all 18 frames. The differential recovery errors were below 0.00006% from floating-point arithmetic. The test does not quantify absolute photometric accuracy or performance on extended emission.

We also [repeated the earlier 182 injections](cross_bright_replay.csv) at the same positions on eight frames. The number of continuum measurements within 1% changed from 182 to 180 and the number of lines from 181 to 179. The largest errors were 1.66% and 3.37%. The [WFI01 example](../examples/cross_orders/wfi01_fronts.png) had no stars triggering the wide profile. Its prediction and fitted model were pixel-identical to the previous version with its original catalogue.

## Reproduce the comparisons

Use the [catalogue sources and credits](CROSS_RESPONSE.md#reproduction), the [new pointing catalogue](cross_front_stars.csv), the [other fields](cross_response_validation_stars.csv) and [13 additional bright candidates without motions](cross_bright_static_stars.csv). The validator combines the catalogues automatically. The local Gaia DR4 positions and 2MASS coverage can differ from live queries. Run from the checkout with the package installed and L2 files under `$MAST_ROOT/PROGRAM/L2/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=outputs/cross_orders/bright
mkdir -p "$OUT"
python calibration/build_cross_bright.py "$MAST_ROOT" "$OUT/rebuilt.npz" --workers 3
cmp "$OUT/rebuilt.npz" src/roman_wfi_grizli/references/g150_cross_bright_v1.npz

python -m calibration.validate_cross_bright \
  "$MAST_ROOT"/1033/L2/r0103301003001002001_0001_*_grism_cal.asdf \
  "$MAST_ROOT"/1033/L2/r0103303001001005001_0003_*_grism_cal.asdf \
  "$MAST_ROOT"/1061/L2/*1002001_000[2468]_*_grism_cal.asdf \
  --products --inject --workers 3 -o "$OUT"
python -m calibration.plot_cross_bright "$OUT" --workers 3
```

Open `index.html` or `bright.pdf` in the output directory. The FITS files contain the native model, cleaned rate, valid-pixel mask, star diagnostics and independent prediction. Omit `--inject` to skip the unmasked and masked injection runs. The validation script selects files by name, so verify all 18 manifest entries are available for the full comparison.
