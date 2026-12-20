# G150 bright stars, recurring ridges and diffuse sky

[Run the model](../README.md#model-bright-star-cross-orders) · [30-frame measurements](cross_shape_metrics.csv) · [Science checks](CROSS_SCIENCE.md) · [Field selection](CROSS_FIELDS.md) · [Six reported examples](../examples/cross_orders/shape.jpg)

The largest improvement is close to the ordinary stellar spectrum. On 12 additional program 1048 stars the median 90th-percentile residual 60–170 pixels from the axis fell from 0.330 to 0.248 DN/s per pixel. All 12 improved in that interval. The corresponding change across the full 60–700 pixel region was much smaller, 0.106 to 0.104. The outer wings alone got slightly worse in most of these fields.

The upper and lower arcs visible in the stack below recur at similar positions relative to the GDPS anchors. The sky surface scarcely changes them. The optional ridge fit addresses a portion of that signal. Residuals near the axis and sharp fronts can still overwhelm a faint spectrum.

![Median residual from 12 targets aligned in their own GDPS frames, with separate sky and ridge comparisons](../examples/cross_orders/structure.png)

The figure uses full fits. Each image is divided by the estimated H-band flux density of its primary star before taking a signed pixelwise median. Two sources of the same H magnitude can have different dispersed profiles. The stack shows coherent features and can hide large individual residuals of opposite signs. The last panel includes the extra stellar correction using a constant sky level for display.

## What changes in the model

1. **Predict each star separately.** The [inner response](../src/roman_wfi_grizli/cross_order_inner.py) uses 4-pixel samples with a signed transverse coordinate. The mean profile and its dependence on field position and J/H colour are learned from 218 placements of 46 stars. The fit includes quadratic field terms and a robust loss in asinh-transformed surface brightness per Jy. It limits the total weight of repeats and interpolates across the central stellar spectrum. The profile blends into the [earlier response](CROSS_RESPONSE.md) before adding other stars. The independent catalogue prediction is recorded in `PREDICT` during hybrid fits.
2. **Register the bright edges.** After the per-star adjustment, fit small local displacements along Y on successively finer scales. Compare the same columns at different Y values to suppress unrelated continua. Use the same masks for the residual and the displacement derivative. Estimate a further slowly varying column component before interpolating along a front. This reduces copies of resolved spectra in their extraction sidebands.
3. **Fit remaining oblique features.** After the [wide-wing adjustment](CROSS_BRIGHT.md), select spatial Fourier modes with excess power away from the horizontal and vertical axes. Restrict changes to the projected bright wings and bound the correction by the local model. A broader directional filter gave visually cleaner rays but attenuated artificial emission lines. The adopted filter is more selective. A final Gaussian smoothing of the bright interior uses widths of 20 pixels along Y and 4 across X, tapering away from the axis and near steep Y gradients. This acts on the model alone. It reduced the 95th-percentile apparent line signal at the 67 development sites in the inner wings from 15.47σ to 5.75σ.
4. **Preserve separate products.** `CLEAN` is the input L2 rate minus the primary stellar model. `VALID` records which pixels could enter estimation. `INNERRF` identifies the calibration. `--method predict` keeps the stellar model independent of detector rates. `--fixed-shape` disables the adaptive refinements. Adding `--background` estimates a separate absolute `SKY` from `CLEAN`. Use `CLEAN - SKY` to remove it once.

The calibration describes combined light in the exposures. An individual ridge has no measured order-pair identification or monochromatic efficiency. It may include scatter, higher orders, blends or residuals of the fitted response. No changes are made to ABSFLUX, the input L2 files or their DQ and ERR arrays. The fit does not estimate model covariance.

## Held-out detector columns

The earlier model is the [wide bright-star fit](CROSS_BRIGHT.md) evaluated with the same catalogue as the new model. All stellar fits exclude eight consecutive detector columns every 64 pixels, including the throughputs fitted to the exposure. Scores use 8 × 8 medians on those columns with at least 48 good pixels and a common sky from unhidden, faint pixels. Zone statistics need at least 50 cells. Values are medians across the eligible frames in DN/s per pixel.

| Region or statistic | Previous | Standard hybrid | Frames improved |
|---|---:|---:|---:|
| Near the axis, 18–60 pixels | 1.442 | 1.064 | 25 / 27 |
| Inner wings, 60–170 pixels | 0.367 | 0.287 | 28 / 29 |
| Outer wings, 170–700 pixels | 0.102 | 0.106 | 9 / 29 |
| Full region, 60–700 pixels | 0.106 | 0.100 | 19 / 30 |
| Front contrast, 24 pixels in Y | 0.214 | 0.209 | 24 / 28 |
| Dark trough, signed second percentile | −0.180 | −0.187 | 19 / 28 |
| Same-column structure, 96 pixels apart | 0.097 | 0.092 | 28 / 30 |

The first four rows measure the 90th percentile of the absolute residual. The first three cover 0 < v < 2000, the full region −3000 < v < 4300 in the normalized stellar frame. Front contrast uses the 95th percentile of the absolute difference in a fixed band around the leading bow. The trough compares each cell to its two neighbours 24 pixels away. A less negative value is better. The median trough worsened even though more individual frames improved. The last row uses the 90th percentile of absolute differences.

The 30 frames contain 22 distinct primary stars. Six reported examples influenced development. Twelve additional placements include repeat visits. Twelve program 1048 primaries, with estimated H from 4.86 to 7.85, do not occur in the training targets. Each half of the profile was calibrated on the earlier [193 placements](cross_bright_training.csv) plus 25 additional placements from programs 1012–1014. We excluded one blended calibration system. See [the catalogue audit](CROSS_FIELDS.md) for a WFI12 coverage fix made after visual inspection. The first program 1048 comparison preceded the last smoothing change, which was chosen from the six development frames. The recurring-ridge experiment followed inspection of the aligned residuals. These comparisons test transfer to different stars, with some image-informed choices. They are not a prospective test of the final method on untouched fields.

## Recurring ridges

`--residual-star SOURCE_ID` adds a fit for **one** bright contaminating star, identified by its exact catalogue ID. It requires adaptive hybrid mode and a star with `used_inner` true. It is optional. The model uses the [repeat template](../src/roman_wfi_grizli/cross_order_stack.py) learned from 25 placements of 17 calibration stars. Repeats of one star are combined first. A local fit estimates the amplitude and two displacement derivatives of the signed residual pattern relative to a smooth background. Changes are bounded at half the fitted stellar light. The output records `STACKID`, `STACKREF` and `used_stack`. The fitted sky is recomputed if requested. The primary contamination model always excludes that sky.

For the WFI08 example, supply a local catalogue that includes the close pair. The source ID belongs to the brighter member. The separate `--protect` option takes the coordinates of the science target in degrees.

```bash
roman-wfi-cross-orders r0103303001001005001_0003_wfi08_grism_cal.asdf \
  --gaia-catalogue calibration/cross_response_validation_stars.csv \
  --method hybrid --residual-star 2161688071217418240 --background --preview \
  -o outputs/wfi08_ridges
```

[The ridge test](cross_stack_metrics.csv) uses the same hidden columns for both stages. The fixed version directly transfers the learned template, scaled by stellar flux and local brightness. The aligned version adjusts it to each exposure. In the 60–170 pixel zone the extra fit improved 27 of 29 measurable frames relative to standard hybrid. All 12 new fields improved there, with the median going from 0.248 to 0.216. The 18–60 pixel results improved in 24 of 27 measurable frames. Per-frame values below are 90th-percentile absolute residuals.

| Program and detector | Region | Earlier wide model | Standard hybrid | With ridge fit |
|---|---|---:|---:|---:|
| 1033 WFI08 | 18–60 | 1.031 | 0.672 | 0.525 |
| 1033 WFI08 | 60–170 | 0.367 | 0.525 | 0.371 |
| 1033 WFI04 | 18–60 | 0.840 | 0.615 | 0.590 |
| 1033 WFI04 | 60–170 | 0.421 | 0.352 | 0.352 |
| 1048 WFI14, H ≈ 4.86 | 18–60 | 1.974 | 2.153 | 1.581 |
| 1048 WFI14, H ≈ 4.86 | 60–170 | 1.289 | 1.186 | 1.097 |

The ridge test caps each native pixel's correction at 50% of its fitted stellar light and verifies that the standard fit reproduces every comparison region before writing scores. Across the 30 frames the full-region median fell from 0.100 to 0.096 DN/s per pixel. One primary has no inner wings on the detector, so its standard fit stays unchanged. The outer-wing median dropped from 0.106 to 0.105, still above the previous 0.102. The median dark trough remained near −0.187.

WFI08 still shows alternating bright and dark rays beside the stellar spectra. On the brightest WFI14 many pixels in the arms are excluded by DQ. Its full-region score worsened from 0.197 to 0.210 even with the ridge fit. No method here reconstructs the missing measurements. The gain in a sector does not establish that an individual extraction there is unbiased.

## Protecting science targets

Use `--protect RA DEC` for one or more first orders at their exposure-epoch sky coordinates. The default 8-pixel radius follows the in-flight +1 trace and its endcaps. It does not apply registration offsets or proper motions. Use an appropriately sized `--mask` for registered traces or extended targets. In 106 projected spectra on the new fields, including 18 sources with off-detector direct positions, the mask covered every valid sample of an independently dense wavelength grid.

We repeated the [injection experiment](CROSS_SCIENCE.md) at 535 locations on 18 exposures. The [pooled comparison](cross_stack_science.csv) labels standard hybrid as `previous` and the optional ridge fit as `current`. With a core exclusion of 2.5 spatial Gaussian widths rounded up, the 95th-percentile absolute error in recovered continuum / line flux was 0.046% / 0.021% for both fits. Without a mask it was 5.02% / 5.39% and 5.34% / 5.39% respectively. The ridge fit reduces some coherent contamination but can worsen continuum recovery. Inspect both reductions and retain individual exposure checks. A small change in injected flux does not constrain the additive residual already present at the same location.

## Optional diffuse background

The [sky estimator](../src/roman_wfi_grizli/cross_order_background.py) starts from 64-pixel tiles and fits robust smooth surfaces on scales down to about 128 pixels. The [background test](cross_background_metrics.csv) holds the stellar model fixed and leaves one fifth of 128 × 128 patches out of the sky fit. The median per-frame 90th percentile of absolute patch medians changed from 0.0417 to 0.0237 DN/s per pixel outside bright regions (stellar model below 0.01 DN/s), improving in all 30 frames. Across all regions it changed from 0.0383 to 0.0271, improving in 29 of 30 frames. All six original control exposures improved, from 0.0378 to 0.0250. See the [background comparisons](../examples/cross_orders/background.png).

On 554 injected continua the median direct losses at Gaussian widths 1.2, 4, 12 and 48 pixels were 0.75%, 2.29%, 7.52% and 23.56%. A free local offset per row reduces the last two to 0.28% and 9.90%. Explicit masks covering the injections kept the surface identical. Leave sky subtraction off for diffuse-emission measurements unless a suitable exclusion mask is available.

## Reproduce the comparisons

Run in Bash from the checkout with the package installed. Point `MAST_ROOT` at the archive containing the [original training files](cross_bright_training.csv), [earlier validation files](cross_bright_validation.csv) and [control exposures](validate_cross_background.py) under `PROGRAM/L2/`. Place the [38 additional files](CROSS_FIELDS.md) directly in `FIELDS`. Use a fresh output directory to avoid mixing products across versions. The commands with `--products` write several GB of native detector images.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MAST_ROOT=/path/to/roman/mast
FIELDS=outputs/cross_orders/fields/data
OUT=outputs/cross_orders/shape
mkdir -p "$OUT"

python -m calibration.build_cross_inner "$MAST_ROOT" "$FIELDS" \
  "$OUT/g150_cross_inner_v1.npz" --workers 3

legacy=()
while IFS=, read -r name star group
do
  legacy+=("$MAST_ROOT/${name:2:4}/L2/$name")
done < <(tail -n +2 calibration/cross_bright_validation.csv)

python -m calibration.validate_cross_shape "${legacy[@]}" "$FIELDS"/r01048*.asdf \
  --products --workers 3 -o "$OUT"
python -m calibration.validate_cross_stack "$OUT/cross_shape_metrics.csv" \
  "${legacy[@]}" "$FIELDS"/r*_grism_cal.asdf --products --workers 3 -o "$OUT/rescal"
python -m calibration.plot_cross_shape "$OUT" --workers 3
python -m calibration.validate_cross_background "$OUT"/r*_cross_orders.fits \
  --control-root "$MAST_ROOT" --inject --products --workers 2 -o "$OUT/sky"
```

In the commissioning workspace the 18 earlier files are split across several directories. Replace the loop with `mapfile -t legacy < outputs/cross_orders/bright/paths.txt` there. The validators match inputs by basename. The gallery in `index.html` includes the optional fit wherever the selected primary has visible inner wings. The 30 pages in `shape.pdf` compare the standard reductions. The displayed images use full fits. The CSV measurements come from separate fits with exclusions.

The builder creates a candidate calibration without changing the installed package. The standard fits use the bundled inner profile. The ridge validator writes a fresh `residual_template.npz` for the hidden-column tests and uses the bundled profile for the gallery FITS. To compare the two stellar fits on the same 535 injected spectra, use the first six files in manifest order and the 12 program 1048 frames.

```bash
science=("${legacy[@]:0:6}" "$FIELDS"/r01048*.asdf)
python -m calibration.validate_cross_science "${science[@]}" --modes open core \
  --workers 3 -o "$OUT/standard"
python -m calibration.validate_cross_science "${science[@]}" --modes open core \
  --stack "$OUT/rescal/residual_template.npz" --compare "$OUT/standard/cross_science.csv" \
  --workers 3 -o "$OUT/rescal/science"
```

The last command produces `cross_science_summary.csv`, archived here as [cross_stack_science.csv](cross_stack_science.csv). See [the science validation](CROSS_SCIENCE.md#reproduce-the-comparison) to repeat the test without the final smoothing step.
