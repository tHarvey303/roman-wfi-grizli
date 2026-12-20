# G150 cross orders from off-detector stars and sharp fronts

These results describe the two-pixel fit before the [bright-star extension](CROSS_BRIGHT.md). The reproduction script selects that earlier version for both the measurements and the figures.

[Run on one exposure](../README.md#model-bright-star-cross-orders) · [10 detectors at a new pointing](../examples/cross_orders/heldout_1033.jpg) · [8 more detectors including bright stars](../examples/cross_orders/heldout_1061.jpg) · [9 off-detector examples](../examples/cross_orders/heldout_halos.jpg)

The G150 catalogue prediction now includes diffuse light from a star even if neither of its two bow anchors reaches the detector. The hybrid fit also follows fine structure along the fronts. The previous comparison uses the [four-pixel hybrid model](CROSS_RESPONSE.md) on the same input pixels.

## What changed on WFI01

![WFI01 with the original image, revised hybrid model and residuals from both fits](../examples/cross_orders/wfi01_fronts.png)

**C, lower edge.** The feature is consistent with Gaia 1441128309978104832, a 2MASS H = 8.215 star at a projected direct position of (2851, −1765) pixels. Both lower anchors fall outside the calibrated projection onto WFI01. The old model skipped this star even though it was in the catalogue. The order-two projection places the 1.50 µm reference at (2792, −429) and the axis at X ≈ 2788 on the lower detector edge. This provides a position for the diffuse light without extrapolating the detector distortion.

The contrast across that feature was **+0.05371 DN/s per pixel** before subtraction and after the previous fit. It was **−0.01084** after the new catalogue prediction alone and **−0.00044** after fitting. The slight negative value indicates an overshoot. This is a local brightness difference. It does not measure total flux removed.

**A and B, sharp fronts.** Small shifts can leave alternating dark and bright ridges whose contributions cancel in a broad measurement. The upper-right trough became 27% shallower, while its broad step grew in absolute value. The changes on the left were smaller. These measurements use columns hidden from the fits. WFI01 guided development and is excluded from all holdout totals.

| Region | Metric in DN/s per pixel | Original | Previous fit | New prediction alone | Revised fit |
|---|---|---:|---:|---:|---:|
| A, left | Sharp front | 0.08334 | 0.05362 | 0.05579 | 0.05141 |
| A, left | Dark trough | −0.05725 | −0.04487 | −0.05163 | −0.04309 |
| A, left | Broad step | +0.09177 | −0.00212 | −0.00695 | −0.00063 |
| B, upper right | Sharp front | 0.17129 | 0.07815 | 0.10712 | 0.05837 |
| B, upper right | Dark trough | −0.10325 | −0.07158 | −0.09598 | −0.05229 |
| B, upper right | Broad step | +0.16906 | +0.00225 | −0.00984 | −0.00472 |

## From catalogue to corrected exposure

1. Select Gaia stars to G < 14 by default, allowing a 3200-pixel margin around the detector. Use the [stellar continuum and field-dependent response](CROSS_RESPONSE.md) for the two bows. Separately, fit a local tangent to the 3–5 valid GDPS order-two samples closest to 1.50 µm. This approximate reference is only used to place the broad halo.
2. Scale the [diffuse profile](../src/roman_wfi_grizli/cross_order_halo.py) by the predicted H-band flux density. We combined 70 usable half-images from [45 measurements of 15 stars on 41 program 1088 frames](cross_halo_training.csv). The stack excludes the inner 48 pixels of the ordinary spectrum and interpolates the diffuse component across them. Blend out the earlier wing between −685 and −515 pixels along the halo frame to avoid counting light twice. The measured profile can include scattered light and overlapping cross orders. The order-two position alone does not identify a unique diffraction pair.
3. In hybrid mode fit the existing affine and brightness corrections to the two bows. Fit the halo on 48 × 48 pixel medians outside the central 40 pixels using a gain, two gain gradients and a nuisance background plane. Only the gain correction enters the subtraction. Weak or poorly sampled halos retain their catalogue prediction.
4. Refine the [fronts](../src/roman_wfi_grizli/cross_order_fronts.py) on a 2 × 2 pixel grid. Subtract a smooth local background for estimation and downweight bright vertical continua. The model gradients give a tangent. On strong fronts the residual gradients on the two sides can adjust that direction. Estimate the local correction from 16–24 pixels away in X, interpolating at fractional Y. Require at least four usable samples, downweight outliers and limit the change to the predicted intensity. The final model stays nonnegative and confined to the predicted footprint.

The independent `predict` mode uses steps 1 and 2. In hybrid mode `--fixed-shape` skips step 4. In the FITS `STARS` table, `x2,y2` are zero-based, `used2` flags a halo contribution and `adjust2` records the fractional gain offset and slopes per 500 transverse and 750 along-trace pixels. NaNs mean there was no fitted gain. Check `HALOREF` and `FRONTPIX` in the primary header. The `PREDICT` extension of a hybrid file stores the catalogue prediction before fitting. The original L2 files are unchanged.

## Held-out front comparisons

The [18 target stars](cross_front_holdout.csv) were selected by projected position and brightness before evaluating the revised residuals. Their Gaia IDs and detector frames occur in neither response nor halo training. The 10 program 1033 images share one new pointing. The 8 program 1061 detector frames are even-numbered exposures revisiting stars and fields from earlier validation. These are 18 distinct targets, with correlated observing conditions. Sixteen have JHK measurements. Two use Gaia colours to estimate H, including the H ≈ 6.25 target on WFI09.

The [comparison code](validate_cross_fronts.py) removes columns 16–23 modulo 64 before estimating either fit, including the background and local corrections. Metrics use the same good pixels on those columns. Figures show the full-data fits with 4 × 4 display bins and light smoothing. Each row has a common scale. Blue-grey gaps indicate masked data.

- **Sharp front** measures the 95th percentile of absolute differences between 8 × 8 cell medians 24 rows apart in the same column, within a fixed band around the projected bow.
- **Dark trough** measures the second percentile of a cell minus the mean of the two cells 24 rows above and below. More negative values indicate deeper dark lanes.
- **Broad step** measures the median difference across fixed [inside and outside bands](check_cross_orders.py) at native resolution. It is less sensitive to a displaced thin ridge.

The percentages below are medians of the per-target reductions in absolute residual relative to the previous fit. Noise and true source structure contribute to every statistic. The [full measurements](cross_front_metrics.csv) include the two WFI01 development rows separately.

| Sample | Sharp front lower | Median reduction | Trough shallower | Median reduction |
|---|---:|---:|---:|---:|
| 1033, new pointing | 8/10 | 6.5% | 7/10 | 3.6% |
| 1061, repeat fields | 6/8 | 15.9% | 6/8 | 21.7% |
| All held-out fronts | **14/18** | **10.2%** | **13/18** | **11.4%** |
| H < 7 subset, H ≈ 6.22–6.76 | 4/4 | 35.9% | 4/4 | 40.3% |

All three measures improved relative to the original exposure in all 18 cases. The median reductions from the original were 64.8% for sharp fronts and 53.8% for troughs. **There is a trade-off on broader scales.** The median decrease in the broad step went from 98.5% with the previous fit to 96.8% with this one. Only 5 of 18 broad steps improved over the previous fit. Sharp fronts worsened on 1033 WFI11 and WFI15 and 1061 WFI05 and WFI13. The largest increase was 20.8% on 1061 WFI13. Inspect the remaining streaks and diffuse light near bright cores.

## Off-detector halo comparisons

Compare the median in each row at 40–215 pixels from X2 to the median at 550–800 pixels, using the same hidden cells as above. Take the median difference over 448 native rows starting at Y2 or the bottom of the detector, whichever is higher. The test requires at least two hidden columns of cells in each band and 28 usable rows of cells.

In the original 18-frame test, [nine additional H < 10.5 sources](cross_halo_metrics.csv) contributed only a halo. Three were too far off the detector to measure. Compared with the previous fit, three of the other six improved, two worsened and one was unchanged. Those rows include weak, crowded and partially visible features.

We then searched the remaining detector images for [bright, well-centred halos](cross_halo_holdout.csv) using the same model. We required estimated H < 9.5, 750 < X2 < 3338, −900 < Y2 < 950 and no lower bow projection. This yielded nine additional frames of six stars in program 1061. Five stars also appear on other detectors in the front test. The [comparison sheet](../examples/cross_orders/heldout_halos.jpg) includes the marked WFI01 above the nine test rows.

The [absolute contrast](cross_halo_bright_metrics.csv) decreased in **8 of 9** frames relative to the original, by a median **85.5%** with the catalogue alone and **92.7%** after fitting. Two views of the same H = 6.764 star went from +0.1605 and +0.0985 to −0.0100 and −0.0002 DN/s per pixel. On WFI05 a weaker contrast of +0.0134 became −0.0204. Small contrast can coexist with substantial residual light above or below the measurement band.

## Protection of science spectra

We repeated the [injection test](check_cross_orders.py) on the same eight frames used to check the earlier fit. Three also supplied training measurements. Of [182 injected compact spectra](cross_front_injections.csv), 182 continuum and 181 line measurements changed by less than 1%. The median absolute errors were 0.00062% and 0.0040%, with worst cases of 0.21% and 1.24%. For the largest line error, at (866.36, 1895) on WFI01, excluding the rectangle `mask[1690:2100, 840:893] = True` during both fits brought the error to 0.24%. These differential measurements use the known profile and identical detector noise.

Use an exclusion mask for the target, especially for extended emission. Keep the L2 DQ and ERR. The model cannot recover saturated pixels, and its uncertainty is absent from extraction errors. A check at direct position (300, 2100) on WFI01 gave agreement within 10⁻⁷ DN/s between extraction using `--contamination` and direct extraction from `CLEAN`.

## Reproduce the checks

Run from the checkout with the package installed. Organize the L2 ASDFs under `$MAST_ROOT/PROGRAM/L2/`. The manifests select the files from the globs. Use the [new pointing catalogue](cross_front_stars.csv) and [earlier validation catalogue](cross_response_validation_stars.csv) included here for reproducible photometry. See the [catalogue sources and credits](CROSS_RESPONSE.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=outputs/cross_orders/fronts
mkdir -p "$OUT"
python calibration/build_cross_halo.py "$MAST_ROOT" "$OUT/halo_rebuild.npz" --workers 3

python -m calibration.validate_cross_fronts \
  "$MAST_ROOT"/1033/L2/r0103301003001002001_0001_*_grism_cal.asdf \
  "$MAST_ROOT"/1033/L2/r0103303001001005001_0003_wfi01_grism_cal.asdf \
  "$MAST_ROOT"/1061/L2/*1002001_000[2468]_*_grism_cal.asdf \
  --products --workers 3 -o "$OUT"
python -m calibration.validate_cross_fronts \
  "$MAST_ROOT"/1061/L2/*1002001_000[2468]_*_grism_cal.asdf \
  --halo-sample --products --workers 3 -o "$OUT/extra"

python -m calibration.plot_cross_fronts "$OUT" -o "$OUT/images" \
  --sheets --pdf "$OUT/heldout.pdf" --dpi 130 --workers 2
python -m calibration.plot_cross_fronts "$OUT" -o "$OUT/images" \
  --halos "$OUT/extra" --dpi 115
```

Omit `--products` for measurements only. The package uses the bundled `g150_cross_halo_v1.npz` and `g150_cross_response_v2.npz`. Rebuilding the former from the manifest produced an identical file.
