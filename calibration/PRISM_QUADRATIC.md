# Proposal for `roman_disperser` — first-order P127 trace corrections on all 18 SCAs

We propose an optional per-detector quadratic translation for the ground P127 optical model. It uses six coefficients per axis and preserves the shape and dispersion of the original spectrum. **Evaluate the polynomial once at the undispersed source position.** Re-evaluating it along the dispersed trace changes its length and tilt, as seen in the [SCA1 affine test](PRISM_SCA1.md).

The [coefficient file](prism_quadratic.yaml) covers WFI01–WFI18. It is an experimental overlay for `roman_wfi_prism_optmodel_ctx0001.yaml`, order +1, with source and spectrum on the same SCA. The fit uses RomanCal commissioning products in `roman_0104.pmap`. The current package defaults are unchanged.

## Proposed implementation

Project the source through the L2 GWCS. Given its **one-based** SCA position, use `u = (x_sca − 2044.5) / 2044` and `v = (y_sca − 2044.5) / 2044`. The basis in both coefficient arrays is `[1, u, v, u², uv, v²]`. With zero-based Grizli positions, subtract 2043.5 instead. After `convert_mpa_to_sca`, add the same displacement to every wavelength and spatial sample.

```python
# One source. x_sca and y_sca are the original one-based undispersed coordinates.
block = optical_model["trace_corrections"]["1"][sca]
u = (x_sca - 2044.5) / 2044
v = (y_sca - 2044.5) / 2044
basis = np.array([1., u, v, u*u, u*v, v*v])
trace_sca_x += basis @ block["dx_pix"] + pointing_x
trace_sca_y += basis @ block["dy_pix"] + pointing_y
```

The exposure translation `(pointing_x, pointing_y)` is in detector pixels. Estimate it from the median stellar residual after subtracting the quadratic predictions for the same exposure. Do not combine this correction with the existing detector map or reuse a pointing shift fitted in that map's coordinate convention. The mean pointing over the training exposures defines the zero point of the coefficients.

The reference does not change ABSFLUX. Upstream support would require reading the new keys and applying the translation. A [standalone evaluator](prism_quadratic.py) implements the proposal in this checkout. We checked 81 positions × 121 wavelengths × 18 SCAs against [roman_disperser at 6d19a20](https://github.com/roman-grs-pit/roman_disperser/blob/6d19a207f287544c509b3bce92a8e93ca40b3d28/src/roman_disperser/optical_model.py) with the above calculation applied explicitly. The maximum separation was below 10⁻¹¹ pixel.

## Validation

We jointly fitted 18 detector polynomials and 22 exposure translations on **7,428 stellar spectra of 1,561 Gaia DR3 sources** from programme 1042 on 23–24 October 2026. Each SCA contributed 334–469 spectra. Their convex hulls covered 85.5–90.1% of the detector areas. The extreme corners have less support. Six iterations of reweighted least squares limited outliers, using a common weight for each X/Y pair. We also fitted an affine model to the identical training measurements.

For each test detector we estimated the exposure translation from **other SCAs only**. All three models used the same matches and the same median estimator. The numbers are median absolute X / Y residuals in pixels. X uses the Gaussian centroid in the 1.08–1.34 µm band. Y uses the stellar blue throughput edge, which is an integer-row registration proxy. Stars repeat across observations.

| Test sample | Spectra | Affine | Quadratic | Existing detector map |
|---|---:|---:|---:|---:|
| Later EDF-N, 60 exposures | 17,765 | 1.282 / 2.226 | **0.078 / 0.400** | 0.095 / 0.407 |
| EDF-N subset with unseen Gaia IDs | 641 | 1.432 / 2.103 | **0.084 / 0.459** | 0.110 / 0.462 |
| PFAC, 12 exposures in a separate field | 1,927 | 1.370 / 2.190 | **0.149 / 0.672** | 0.129 / 0.659 |

Later EDF-N spans 31 October–18 November 2026. The subset contains 322 stars absent from the training matches on every detector. The pointing estimate still uses the other SCAs in each exposure. PFAC (programme 1088, 17 October) has 547 stars and no training IDs. The quadratic's 90th percentile errors are 0.19 / 0.98 pixel on later EDF-N and 0.42 / 1.83 pixels on PFAC. Without exposure pointing the medians are 0.21 / 1.08 and 11.02 / 10.38 pixels respectively. The static coefficients alone cannot remove those pointing differences.

![Median position errors, residual tilt and Hα stacks per SCA](prism_quadratic.png)

The [stellar table](prism_quadratic_validation.csv) gives per-SCA counts, training coverage, error percentiles and tilt. The [galaxy table](prism_quadratic_lines.csv) gives independent line offsets. Three limitations matter for extraction.

- **Trace tilt.** The median stellar X residual changes by +0.47 pixel on WFI14 and +0.41 on WFI17 between 0.83–0.96 and 1.50–1.75 µm. The trend repeats on PFAC. A constant translation preserves this residual. A wavelength-dependent term needs separate validation.
- **Absolute wavelengths.** We median-stacked 3,705 spectra of 282 Euclid galaxies at Hα positions predicted from DESI redshifts. No Roman line detection or recentering was required. The fitted Y residuals range from −0.49 pixel on WFI01 to +0.75 on WFI09. The error bars resample entire galaxies in 150 bootstrap draws. The unresolved Hα and [N II] blend, source morphology and astrometry limit the interpretation of these centroids.
- **Transfer.** WFI09 has the largest PFAC median X error at 0.37 pixel. WFI18 has only 22 usable PFAC spectra of 16 stars. The comparison measures accuracy on coherent matches. It does not measure blind recovery or establish validity on another CRDS context.

As an extraction check, the WFI01 quasar DESI 39633441204994256 recovered 99.8% of the existing field-registered count rate over the same 132 valid detector rows using the notebook settings. This compares pre-calibration count rates for one object.

## Try it in this checkout

From the `calibration` directory, use stellar measurements for one simultaneous exposure from `prism_stars.py`. In this example the science target is on WFI01 and the input table contains the other detectors for that exposure.

```python
from astropy.table import Table
from prism_quadratic import trace
from prism_stars import pointing

shift = pointing(Table.read("anchors.csv"))
spectrum = trace("WFI01", 765.33648, 2654.56710, pointing=shift)
```

The evaluator takes zero-based positions and returns a Grizli `Trace` with wavelengths in Å. Omitting `pointing` evaluates the static polynomial alone.

## Reproduce the fits

Run from the installed checkout with a new output directory. Set `MAST` to the root containing `1042/L2` and `1088/L2`, `GAIA` to the directory containing the two Gaia DR3 CSVs, and `ABSFLUX` to `roman_wfi_prism_absflux_0001.asdf` for the stellar template. To repeat the galaxy check, set `SPECZ` to the [EDF-N catalogue directory](PRISM_SCA1.md#reproduce).

```bash
OUT=outputs/prism_quadratic
mkdir -p "$OUT"
python calibration/prism_stars.py --data "$MAST/1042/L2" --prefix r0104201001 \
    --gaia-catalogue "$GAIA/edfn.csv" --absflux "$ABSFLUX" --output "$OUT/train.csv"
python calibration/prism_stars.py --data "$MAST/1042/L2" --prefix 'r010420[2345]' \
    --gaia-catalogue "$GAIA/edfn.csv" --absflux "$ABSFLUX" --output "$OUT/edfn.csv"
python calibration/prism_stars.py --data "$MAST/1088/L2" --prefix r01088 \
    --gaia-catalogue "$GAIA/pfac.csv" --absflux "$ABSFLUX" --output "$OUT/pfac.csv"
python calibration/build_prism_quadratic.py --inputs "$OUT" --output "$OUT/validated"
cmp "$OUT/validated/prism_quadratic.yaml" calibration/prism_quadratic.yaml
python calibration/check_prism_lines.py --data "$MAST/1042/L2" --catalogues "$SPECZ" \
    --residuals "$OUT/validated/residuals.csv" --output "$OUT/validated/prism_quadratic_lines.csv"
python calibration/plot_prism_quadratic.py
```

The line check uses the coefficient file beside the evaluator. The plot reads the two small CSVs beside the plotting script. The measurement and line scripts accept `--workers` for multiple processes.
