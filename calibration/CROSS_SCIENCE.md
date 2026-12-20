# Does G150 cross-order subtraction preserve faint spectra?

We refit the [earlier bright-star model](CROSS_BRIGHT.md) and the current `hybrid` model with and without synthetic spectra on six development exposures. Two effects matter for science. Subtraction can change a target's measured flux. It can also leave a feature that looks like a line even when no synthetic spectrum has been added. We report both effects at the same 205 positions.

## Response to added light

Entries give the median / 95th percentile of the absolute percentage error in the extracted flux difference. The core mask excludes pixels within 2.5 spatial profile widths, rounded up, from the contamination fit.

| Width | Exclusion | Previous continuum | Current continuum | Previous line | Current line |
|---|---|---:|---:|---:|---:|
| Compact | None | 0.326% / 1.375% | 0.296% / 1.019% | 0.018% / 0.243% | 0.056% / 0.349% |
| Compact | Core | 0.002% / 0.007% | 0.001% / 0.003% | 0.000% / 0.003% | 0.000% / 0.003% |
| Resolved | None | 14.530% / 36.559% | 1.506% / 5.780% | 2.151% / 9.744% | 0.728% / 6.680% |
| Resolved | Core | 0.024% / 0.061% | 0.016% / 0.048% | 0.007% / 0.075% | 0.002% / 0.045% |

With no exclusion, the resolved continuum and line errors both drop. The compact line error increases slightly. With the core mask the 95th percentile stays below 0.05% for both widths and both flux measurements in the current fit. With the full mask covering the entire injection, the model images before and after injection agree exactly and all flux differences recover the input to within 0.0001%.

## Apparent line signal before injection

Entries give the median / 95th percentile of absolute line signal-to-noise at the same locations. Open fits use no target mask. Full masks cover five spatial profile widths rounded up.

| Region | N | Raw | Previous open | Current open | Previous core | Current core | Current full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bow front | 43 | 6.14 / 39.10 | 1.88 / 5.57 | 1.73 / 5.37 | 2.42 / 10.64 | 1.65 / 9.38 | 3.03 / 23.49 |
| Inner wings | 67 | 1.43 / 6.04 | 2.29 / 12.05 | 1.45 / 5.75 | 2.40 / 11.87 | 1.62 / 5.60 | 1.49 / 5.48 |
| Extended wings | 47 | 0.69 / 1.62 | 0.67 / 1.60 | 0.74 / 1.59 | 0.69 / 1.62 | 0.76 / 1.59 | 0.75 / 1.62 |
| Controls | 48 | 0.89 / 2.01 | 0.88 / 2.01 | 0.88 / 2.01 | 0.88 / 2.01 | 0.88 / 2.01 | 0.88 / 2.01 |
| Partial coverage | 39 | 1.37 / 12.24 | 1.36 / 5.49 | 1.28 / 3.99 | 1.41 / 7.62 | 1.18 / 5.52 | 1.27 / 9.38 |
| All | 205 | 1.18 / 17.52 | 1.25 / 5.60 | 1.08 / 4.84 | 1.16 / 8.03 | 1.09 / 5.83 | 1.09 / 10.98 |

At the fronts the number of apertures with an apparent line above +5 or below −5 falls from 23 of 43 in the raw image to 4 in the open fit and 9 with the core mask. The full mask leaves 18. The front sites remain challenging for the open fit, with a 95th percentile of 15.0% for the error in the response to an injected line.

The apparent continuum signal also warrants caution. Across all sites its absolute signal-to-noise at the 95th percentile is 32.3 in the raw data, 48.7 with the earlier open fit and 33.2 with the current open fit. Core masking increases that value to 71.6 in the current fit. True sky spectra can contribute strongly here, including at the control positions.

## Effect of smoothing the bright inner wings

We repeated the fit with the last [regularization step](../src/roman_wfi_grizli/cross_order_inner.py) disabled. This step blends the fitted model with a Gaussian-smoothed copy in bright parts of the inner wings. The Gaussian widths are 20 native pixels in Y and 4 in X. The correction tapers to zero near the leading bow and at sharp Y gradients. The detector image is unchanged.

Over the same 67 inner-wing sites, the entries give the median / 95th percentile / maximum of absolute line signal-to-noise before injection. The last two columns count apertures above +5 or below −5.

| Exclusion | Without smoothing | With smoothing | Count without | Count with |
|---|---:|---:|---:|---:|
| None | 1.81 / 15.47 / 35.43 | 1.45 / 5.75 / 11.53 | 12 | 6 |
| Core | 2.00 / 14.30 / 25.95 | 1.62 / 5.60 / 13.20 | 12 | 4 |
| Full | 1.62 / 11.44 / 14.06 | 1.49 / 5.48 / 10.06 | 12 | 4 |

We chose the smoothing using these six development frames. The inner-wing measurements quantify the change on the same data. The raw maximum was 9.11, with five apertures above +5 or below −5. The final open fit leaves six such apertures, five of them negative. At zero-based detector coordinates (1961, 2757) in program 1061 exposure 0004 WFI02, the fitted signal was −2.3 in the original image, −35.4 without smoothing and −5.4 with it. In program 1033 exposure 0003 WFI08 near (574, 2433), those values were −9.1, −25.3 and −9.8.

**Practical implication.** Masking a known trace core protects its response in this experiment. Inspect the remaining signal in the target aperture and the local background on both sides. Check faint lines crossing the brightest stars' inner wings or sharp fronts at another detector position or orientation.

## What the two tests measure

**Differential response.** Add a known spectrum to the L2 rate image. Refit the contamination before and after injection, extract each cleaned image, subtract the two extracted spectra and fit the injected line and continuum. The fractional error is the absolute departure of recovered divided by injected flux from unity. Smaller values indicate that the fitting procedure better preserves the synthetic source. With identical detector noise and complete masking, the fitted models must be identical. This check is built into the validator.

**Additive signal.** At the same positions, fit for the line in the original and the corrected exposures **before any injection**. Divide its signed amplitude by the formal uncertainty from the original L2 ERR. This tests the structure already present in an extraction. The positions can intersect real sky sources, ordinary spectra, background gradients and detector artifacts. A large value is a warning about the extraction at that position. The counts above +5 or below −5 in the [summary](cross_science_summary.csv) cannot be interpreted as a false-detection probability.

These quantities can move in opposite directions. A broad exclusion forces the model to interpolate farther, reducing how well it can reproduce a steep edge. With no exclusion, light from the target can enter estimates for neighboring columns. Subtracting that light can depress the extraction sidebands and bias the measured flux upward. Local background fitting does not guarantee an unbiased measurement.

## Sample and extraction

The [validator](validate_cross_science.py) uses the six `reported` detector images in the [bright-star sample](cross_bright_validation.csv), including program 1033 WFI08 and WFI04. These examples guided development. Sites are correlated within each exposure and the measurements describe these six frames. We did not fit or subtract the optional diffuse sky model.

- We placed 205 separated traces by the projected stellar frame and the L2 validity mask. The 43 sites by the leading bow, 67 in the inner wings and 47 in more diffuse wings probe different parts of the stellar light. The 48 controls lie 1,960–2,560 normalized pixels across the detector from the selected star. Other sources can still contribute there.
- A quarter of the candidate positions can move by up to 11 pixels along either axis toward a flagged or otherwise invalid pixel. We require at least 60% of the profile-weighted line and 150 of 241 native rows with more than half the spatial profile available. The `partial` group in the summary contains 39 sites with less than 95% profile-weighted line coverage. This group overlaps the other samples.
- The traces follow the local stellar tilt plus a quadratic term of 0.00002 pixel per row squared. Both the transverse profile and the line use pixel-integrated Gaussians. The 102 compact profiles have transverse σ = 1.1 pixels. The 103 resolved profiles have σ = 3.0 pixels. The line width in pixels is the quadrature sum of the transverse σ and one pixel. The continuum slopes from 80% to 120% of its central value.
- The input line and continuum each have nominal signal-to-noise 5 under the diagonal L2 variance model. All trial spectra in an exposure are inserted together without adding shot noise or changing the ERR or DQ planes. This isolates the response to a faint added signal. The experiment assumes known profiles, centroids and widths. It does not measure source detection completeness, profile mismatch, wavelength errors or absolute flux calibration.
- The [native Grizli extraction](../src/roman_wfi_grizli/extraction.py) uses an aperture radius of three profile widths rounded up, with five additional sideband pixels on each side and a separate constant background per row. We estimate the central continuum with a joint slope and line fit over 241 rows. We refit the integrated line with a free local continuum and slope over the central 65 rows. The formal uncertainties omit covariance, model uncertainty and correlated residuals.
- Masks follow the trace center rounded to the nearest detector pixel. The `open` fits have no target exclusion. The `core` masks exclude ±3 compact or ±8 resolved pixels, rounding 2.5σ up. The `masked` fits exclude ±6 compact or ±15 resolved pixels, covering all injected pixels out to 5σ rounded up. Every fit still rejects invalid L2 pixels.

## Additional program 1048 spectra

The [separate evaluation](cross_science_1048.csv) repeats the same five-sigma line and continuum experiment on all 12 new primaries. It uses 330 sites, including 63 near a front and 93 in the inner wings. The entries below give median / 95th percentile absolute errors in the recovered flux difference for the standard hybrid model.

| Profile | Exposure fit | Continuum | Line |
|---|---|---:|---:|
| Compact, 172 sites | Open | 0.256% / 1.162% | 0.040% / 0.471% |
| Compact | Core mask | 0.0004% / 0.0024% | 0.0001% / 0.0012% |
| Resolved, 158 sites | Open | 1.601% / 8.032% | 0.548% / 8.347% |
| Resolved | Core mask | 0.014% / 0.058% | 0.002% / 0.027% |

Across all 330 positions the 95th percentile of the absolute apparent line S/N changes from 11.40 in the raw exposure to 5.57 in the open fit and 5.46 with core masking. At fronts alone these values are 36.65, 9.29 and 13.85. A core mask can protect added photons while a large foreground signal remains. At one WFI16 crossing near (1834, 989) an apparent −77.7σ line was already present before fitting and remained at −78.3σ afterwards. The underlying spectrum and its sidebands should be checked in individual images.

Repeat with `python -m calibration.validate_cross_science "$FIELDS"/r01048*.asdf --modes open core --workers 3 -o outputs/cross_orders/shape/science`. The output is `cross_science_summary.csv`. The additional ridge experiment uses `--stack` as described in [the calibration notes](CROSS_SHAPE.md#recurring-ridges).

## Reproduce the comparison

Run from the checkout with the package installed. Use the same input L2 files in all commands. The sample is selected by filename. The commands below assume a local archive with the layout `$MAST_ROOT/PROGRAM/L2/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=outputs/cross_orders/science
frames=(
  "$MAST_ROOT"/1061/L2/r0106102002001002001_0006_wfi04_grism_cal.asdf
  "$MAST_ROOT"/1033/L2/r0103301003001002001_0001_wfi09_grism_cal.asdf
  "$MAST_ROOT"/1061/L2/r0106102002001002001_0002_wfi03_grism_cal.asdf
  "$MAST_ROOT"/1061/L2/r0106102002001002001_0004_wfi02_grism_cal.asdf
  "$MAST_ROOT"/1033/L2/r0103303001001005001_0003_wfi08_grism_cal.asdf
  "$MAST_ROOT"/1033/L2/r0103303001001005001_0003_wfi04_grism_cal.asdf
)
python -m calibration.validate_cross_science "${frames[@]}" \
  --workers 3 --previous -o "$OUT/previous"
python -m calibration.validate_cross_science "${frames[@]}" \
  --workers 3 --unregularized -o "$OUT/unregularized"
python -m calibration.validate_cross_science "${frames[@]}" \
  --workers 3 --compare "$OUT/previous/cross_science.csv" \
  --ablation "$OUT/unregularized/cross_science.csv" -o "$OUT/shape"
```

The `--previous` option selects the [earlier bright-star fit](CROSS_BRIGHT.md). The `--unregularized` option sets only the last smoothing correction to zero in each validation worker. Each run writes every position and measurement to `cross_science.csv`. The comparison verifies that the probe positions, input rates and coverage match before writing `cross_science_summary.csv`. Percentiles are pooled over individual probes. Error columns are absolute percentages and S/N columns summarize absolute values in formal L2 units.
