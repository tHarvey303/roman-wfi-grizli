# P127 first order on SCA1

**Keep the existing field registration for extraction.** The [proposed coefficients](prism_sca1.yaml) remove most of the ground-model offset on EDF-N. They leave position-dependent errors of several pixels near the edges and introduce a tilt across the band. Only 17.5% of the EDF-N measurements land within one pixel in both coordinates. This experiment leaves the package defaults and reference files unchanged.

![SCA1 residual maps, stellar tilt, quasar trace and stacked Hα blend](prism_sca1.png)

## What was tested

We projected Gaia DR3 sources through the L2 GWCS and evaluated P127 `ctx0001` order +1. For each wavelength we added both displacements to the original dispersed SCA coordinates after the mosaic-to-detector conversion. The one-based reference pixel is 2044.5 on each axis. For zero-based arrays the normalized coordinates are

```python
u = (trace.x - 2043.5) / 2044
v = (trace.y - 2043.5) / 2044
dx = -27.915 + 4.668*u + 7.593*v
dy =   4.411 + 6.642*u - 34.909*v
```

We checked this against the one-based output of [roman_disperser at 6d19a20](https://github.com/roman-grs-pit/roman_disperser/blob/6d19a207f287544c509b3bce92a8e93ca40b3d28/src/roman_disperser/optical_model.py), applying the formula explicitly after `convert_mpa_to_sca`. Across 81 source positions and 121 wavelengths the maximum separation was 4.6 × 10⁻¹² pixel. The test exercises the Python trace evaluator. Upstream does not read the proposed stanza in that revision.

## Stellar positions

We searched all 89 WFI01 prism exposures in programme 1042 and 12 in programme 1088, using the [commissioning match criteria](README.md#construction). The angular projection centred the search. Neither the proposed coefficients nor the fitted map entered the selection of SCA1 stars. Of 3,059 candidates, 1,745 passed the signal and spatial consistency tests. Requiring successful pixel-integrated Gaussian fits away from their bounds in all three bands left 1,660 measurements of 573 distinct stars. Stars repeat across exposures.

The table gives **median absolute X / Y residuals in detector pixels** without a fitted exposure shift. X measures the centroid at 1.08–1.34 µm. Y measures the stellar blue throughput edge against the same 12.5% template threshold as the registration pipeline. The integer edge is a proxy for Y registration, with limited precision for absolute wavelengths.

| Sample | Spectra | Ground | Proposal | Existing static map |
|---|---:|---:|---:|---:|
| EDF-N, 23 October 2026 | 134 | 29.12 / 15.00 | 1.04 / 2.15 | 0.47 / 0.46 |
| EDF-N, all dates | 1,555 | 29.95 / 17.00 | 1.06 / 2.10 | 0.25 / 0.95 |
| PFAC, 17 October 2026 | 105 | 19.96 / 15.00 | 10.32 / 7.73 | 11.37 / 9.71 |

The first row is a subset of the second. PFAC predates the stated pedigree date and has large exposure-wide shifts. EDF-N includes four 30 November exposures used to train the static map. The transfer test below excludes those exposures.

## Distortion and tilt

After removing a common translation measured on WFI02, 07, 10 and 12 in each exposure, the proposal's median absolute errors are 0.37 / 0.74 pixel in the central half of each axis and 1.95 / 4.67 pixels within 511 pixels of an edge. The upper maps show signed medians in 511-pixel cells. The X residual changes sign across opposite corners and the Y residual rises at both ends.

The proposal also changes the spectrum itself. Across 0.75–1.85 µm it shortens the median Y span by 3.29 pixels and shifts the red end by −0.71 pixel in X relative to the blue end on the test grid. Fitting the **same native pixels** in the 0.83–0.96 and 1.50–1.75 µm bands, the median red-minus-blue X residual increases from +0.077 to +0.507 pixel on EDF-N and from +0.082 to +0.511 on PFAC. Applying one translation per undispersed source preserves the measured ground-model tilt.

### Transfer to other stars

To test the spatial dependence we fitted one translation per source as a function of its **undispersed** detector position. We used only 134 spectra from 23 October and subtracted the independently measured pointing before fitting. The EDF-N test excludes every matched Gaia ID from 23 October and the static map training exposures. PFAC has no Gaia IDs in common with EDF-N. Each entry below includes the same independent pointing shift.

| Model | EDF-N, 976 spectra of 390 stars | PFAC, 105 spectra of 44 stars |
|---|---:|---:|
| Supplied coefficients at every trace sample | 1.113 / 2.180 | 1.028 / 1.995 |
| Supplied coefficients once per source | 1.126 / 1.984 | 1.053 / 1.588 |
| Refit affine per source | 1.207 / 1.866 | 1.058 / 1.476 |
| Quadratic per source | 0.064 / 0.382 | 0.135 / 0.778 |
| Existing detector map | 0.044 / 0.407 | 0.133 / 0.722 |

The diagnostic quadratic uses the basis `[1, u, v, u², uv, v²]` at the source. Its largest additional terms are +5.61 uv in X and +8.63 v² in Y. This supports a spatial correction beyond an affine plane. The test cannot isolate physical optics from the L2 sky-to-detector mapping. These fits are specific to SCA1 and the commissioning context `roman_0104.pmap`.

## Science checks

- **Quasar DESI 39633441204994256.** In the [31 October example](../quasar.ipynb) the proposal is 2.00, 1.72 and 1.45 pixels to the right of the measured blue, middle and red centroids. Using the notebook's Gaussian width of 1.35 pixels, half-width of 6 and the same 132 valid detector rows over 0.85–1.70 µm, the proposal extracts 41.1% of the field-registered count rate. The quadratic with pointing extracts 99.9%. This is a relative aperture test before flux calibration.
- **Hα at DESI redshifts.** We median-stacked 372 continuum-subtracted cutouts of 98 Euclid galaxies from 88 EDF-N exposures, using 6564.61 Å × (1 + z) at each DESI redshift. No Roman line detection or recentering was required. Gaussian fits to the 2D stacks give signed Y offsets of −2.48 pixels for the proposal, −1.83 with external pointing, −0.56 for the quadratic with pointing and −0.76 for field registration. The proposal's 16th–84th percentile interval is [−2.66, −2.23] pixels from 250 bootstrap draws resampling whole galaxies. The Hα and [N II] blend, source structure and catalogue astrometry limit the absolute wavelength interpretation. The lower-right panel averages the central five columns of each stack.

## Reproduce

Run from the installed checkout with local Gaia catalogues, L2 directories, and the commissioning `roman_wfi_prism_absflux_0001.asdf` for stellar matching. Use a fresh output directory. Set `EDFN`, `PFAC` and `ABSFLUX` to the input paths. The optional target check expects `euclid_deep_galcand.ecsv`, `euclid_deep_halpha.ecsv` and `desi_dr1.ecsv` in `SPECZ`.

```bash
OUT=outputs/prism_sca1
mkdir -p "$OUT"
python calibration/check_prism_sca1.py --data "$EDFN" --gaia-catalogue edfn.csv \
    --absflux "$ABSFLUX" --matches "$OUT/edfn.csv"
python calibration/check_prism_sca1.py --data "$PFAC" --gaia-catalogue pfac.csv \
    --absflux "$ABSFLUX" --matches "$OUT/pfac.csv"
for field in edfn pfac; do
    python calibration/check_prism_sca1.py --matches "$OUT/$field.csv" --training "$OUT/edfn.csv"
done
python calibration/check_prism_targets.py --data "$EDFN" --matches "$OUT/edfn.csv" \
    --catalogues "$SPECZ" --output "$OUT/targets"
python calibration/plot_prism_sca1.py --data "$EDFN" --matches "$OUT/edfn.csv" \
    --targets "$OUT/targets" --output "$OUT/prism_sca1.png"
```

Add `--upstream` to the stellar check with the pinned `roman_disperser` Python modules on the import path to repeat the numerical comparison. The CSV files contain measured residuals for the specific overlay. Rerun the measurements when changing its coefficients.
