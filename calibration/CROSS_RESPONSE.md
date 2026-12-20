# Predicting G150 cross orders from stellar photometry

This page documents the earlier four-pixel hybrid fit and its validation. The current model uses this same spectral response with [an additional diffuse halo and finer front refinement](CROSS_FRONTS.md) and [extended light around bright stars](CROSS_BRIGHT.md).

[Run the example](../README.md#model-bright-star-cross-orders) · [Detector measurements](cross_response_metrics.csv) · [Injected spectra](cross_response_injections.csv) · [Build the response](build_cross_response.py)

The **prediction** uses stellar coordinates, broad-band photometry and L2 pointing information. The **hybrid model** starts from that prediction and measures residual shifts and brightness corrections in the individual exposure. Both use the same calibration across all 18 SCAs.

![WFI01 at the same stretch before subtraction, catalogue prediction, residual after prediction, original fit residual, hybrid model and final residual](../examples/cross_orders/prediction.png)

The six panels use the same asinh stretch and sky level for the data, with 4 × 4 pixel bins and light smoothing for display. Masked pixels appear dark. The FITS product retains native resolution. The vertical stellar spectra remain available for normal Grizli extraction.

## What the model predicts

The [Roman grism design](https://roman-docs.ipac.caltech.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/grism) has two diffractive surfaces. Different orders on the two surfaces produce large, defocused spots. [Gong et al., section 6.2 and figures 17–18](https://ntrs.nasa.gov/citations/20210010853) describe the paired (0,1) and (1,0) images and the paired (1,2) and (2,1) images. These are the two families in the model.

**The calibration measures an effective response.** Broadband flight data constrain the sum of the light much better than the individual diffraction efficiencies or the monochromatic PSFs. We use physical assumptions for their wavelength dependence and learn the morphology and absolute DN/s scale from stars. The response can include other broad stellar light. It is an experimental G150 contamination correction and has no effect on the ABSFLUX calibration.

### Star positions and spectra

1. Propagate Gaia to the exposure epoch. Use the GWCS for selection and the [in-flight GDPS model](GDPS.md) for the order 0 and order 1 anchors at 1.50 µm. The earlier fit used a 2200-pixel margin. Photometric modes now use 3200 pixels. The [anchor conventions and fallback geometry](CROSS_ORDERS.md#model-construction) are shared with the original fit.
2. Use 2MASS point-source magnitudes if available. A separate table needs `ra,dec,j_m,h_m,k_m` in degrees and Vega magnitudes. If provided, `ph_qual` must be AAA and `cc_flg` must be 000. Match to Gaia positions propagated to epoch 2000 within 1 arcsec and reject an infrared match if a second Gaia candidate lies within 2 arcsec. Pre-matched magnitudes in the Gaia table should already be quality filtered. For close pairs of comparable brightness we use individual Gaia colours to avoid counting the same infrared light twice.
3. Estimate missing J, H and Ks magnitudes using the median G minus infrared magnitude as a function of BP−RP in programs 1042 and 1088. Scale these estimates to any available measured bands. Without a Gaia colour, at least two measured infrared bands are needed. The fallback clamps to the sampled colour range. This early validation excluded stars without proper motions. Current photometric fits retain G < 12 stars with missing motions at their catalogue positions.
4. Convert to Jy using the [IRSA 2MASS zero points](https://irsa.ipac.caltech.edu/data/SPITZER/docs/dataanalysistools/tools/pet/magtojy/ref.html). Interpolate the log ratio of measured flux to a Planck curve in log wavelength. Gaia colour sets a coarse apparent temperature and controls the short extrapolation blueward of J. This is a smooth observed continuum. Detailed stellar lines, variability, parallax and extinction corrections are outside its scope.

### From wavelength to detector pixels

The [training manifest](cross_response_training.csv) fixes the two GDPS anchors, field angles, photometry and wing for each training sample. It has **568 half-images of 43 stars in 169 detector frames** from programs 1042 and 1088, covering all 18 SCAs. We selected bright, relatively isolated stars with H < 10.21 and sufficient detector coverage. The two sides and multiple visits to a star are correlated.

The builder masks bad pixels, takes 4 × 4 medians, estimates a sky pedestal and median-filters along X to suppress narrow spectra. It removes the local trace tilt and normalizes the order separation to 1350 pixels. Alignment alternates a robust mean image with a smooth distortion fit across the focal plane. Reflection reverses the sign of the field X coordinate. The two families overlap smoothly.

For each family we approximate a reference spot at 1.5 µm, initially centred at one half or three halves of the order spacing. Its displacement and extent relative to the refracted zero order scale with wavelength. The small chromatic translation of order zero is approximated by a 56-pixel offset of the expansion origin. The spectral integral uses 71 equally spaced wavelengths from 1.00 to 1.91 µm. For an order pair the relative weight is

```text
s = wavelength / 1.50
eta(m) = sinc(1.31 / wavelength - m)^2
weight(m,n) = 2 × eta(m) × eta(n) × Fnu(wavelength) / (wavelength × s²)
```

Wavelengths are in µm and sinc uses the NumPy convention. The ideal phase ramp is a prior motivated by the 1.31 µm design peak. The factor of two combines both permutations. The inverse wavelength term converts Fnu to relative photon counts in equal wavelength intervals. The inverse area factor accounts for expansion of the spot.

A nonnegative Richardson–Lucy inversion of the reference stack uses 20 iterations, finite support and smoothing to estimate the two spots. We exclude the parent core from this inversion. The resulting wavelength weights are normalized to a reference stellar continuum. We then calibrate the sharp broadband profile and fit a regularized correction for field angle and J/H colour against the individual training images.

For speed, the packaged reference stores the response to six linear interpolation basis functions. Multiplying by the six stellar flux samples gives the wavelength integral for that piecewise-linear spectrum. We evaluate each wing at its field position, invert the distortion and sum predictions on the detector. A taper protects the central 18 template pixels on each side of the parent trace, rising to full strength at 68 pixels.

### Optional correction using the exposure

The hybrid fit starts with all predicted stars present. For each star it holds the other contributions fixed and fits differences 96 detector rows apart in the same column. This suppresses the pedestal and smooth continua. The fit excludes the central 86 pixels and uses robust Cauchy weights with priors on six affine terms and three gain terms per component. It retains the catalogue prediction when there are too few usable pairs.

The final refinement uses the residual along the predicted ridge at X distances of 16–40 pixels on both sides. A clipped, smoothed background estimate suppresses large-scale sky differences. The local update rises from zero at twice the block noise to full strength at twelve times the noise. `--fixed-shape` disables the local update while retaining the fitted affine and gain corrections. Use `--method predict` to skip **all** data-driven adjustments.

## Reading the result

- The primary array is the total model in DN/s. Use it once via `--contamination` with the original exposure. `CLEAN` is the original detector rate minus that primary array.
- `PREDICT` holds the independent photometric prediction in hybrid files. In predict mode it is already the primary array. Subtracting `PREDICT` from the hybrid primary isolates the correction inferred from the exposure.
- `VALID` records the fitting mask. The model predicts through gaps. Keep the original L2 DQ and ERR. The model uncertainty is absent from the reported extraction errors.
- `STARS` lists the propagated coordinates, zero-based direct and anchor positions, field angles in degrees, input photometry and predicted Fnu in Jy at the six `SEDWAVi` wavelengths. `sed_source` records Gaia, one or two infrared bands, JHK or none. Check `used0` and `used1` for overlap of a nonzero model with the lower and upper regions.
- In the photometric modes, `adjust0` and `adjust1` give two shifts in detector pixels applied to the sampling coordinates, four linear distortion terms per 600 template pixels in row-major order, a fractional gain correction and two gain slopes per 600 pixels. NaNs indicate that this component received no fitted correction. The `XOMETHOD` and `TEMPLATE` headers identify the calculation.

## Performance

The [validation script](validate_cross_response.py) withholds columns 16–23 modulo 64 from every fit, including local refinement. The catalogue prediction uses no detector rates. We measure all methods in the same hidden 4 × 4 cells. The bow aperture follows the [original pre-fit geometric edge](check_cross_orders.py), taking the median difference between inside and outside bands across at least six hidden block columns. The percentage is the median of one minus the absolute residual contrast divided by the absolute original contrast, computed per measurement. **This statistic measures how visible the edge remains.** Estimating the fraction of contaminating flux removed would require an independent measurement of the total flux.

The bright sample uses predicted Vega H < 10.5, including stars with Gaia-based estimates. 106 of the 124 bright bow measurements have all three infrared bands. None of the 38 bright stars used for these edge tests appear in the training manifest. We used 1061 and WFI01 to compare refinement choices, then evaluated the other 17 detectors of 1033 after fixing the method. Repeated stars, nearby apertures and overlapping waves limit statistical independence.

| Detector frames | Bright bow measurements | Original empirical fit | Gaia prediction | Prediction with available 2MASS | Hybrid | Improved with hybrid |
|---|---:|---:|---:|---:|---:|---:|
| 1061, 144 frames | 101 | 89.4% | 92.0% | 93.1% | 97.6% | 100 |
| 1033, 18 frames | 23 | 94.1% | 92.1% | 92.5% | 96.5% | 23 |
| 1033, reserved 17 only | 21 | 93.2% | 92.1% | 92.8% | 96.3% | 21 |
| Both programs, 162 frames | 124 | 90.4% | 92.1% | 93.1% | **97.6%** | **123** |

Including fainter candidates, 401 of 421 measured bow contrasts improved with a median decrease of 89.7%. One bright measurement on `r0106102002001002001_0005_wfi10` worsened from +0.0206 to −0.0420 DN/s. Its zero-order anchor is at X = 4425, so only a partial wing is visible. This is a reason to check edge-of-detector predictions.

**Broad structure.** The fan test compares the median brightness 150–410 template pixels from the axis to that at 880–1100 pixels in the same rows, over distances of 1000–1650 pixels along the template. The hybrid method reduced the absolute contrast in 111 of 130 bright fan measurements. The median decrease was 86.5%, similar to the previous fit. Other spectra and illumination in the outer bands affect this measurement. A separate measure, the 90th percentile of absolute differences 96 rows apart, fell by a median 56.2% in the bows and 29.1% in the fans. These differences also include detector noise and genuine sources.

**Native pixels.** We repeated the hybrid test on the [18 detectors of the 1033 pointing](cross_response_native_1033.csv) with `check_edges` in [check_cross_orders.py](check_cross_orders.py). This uses the same withheld columns and requires 20 usable native columns across the bow. We matched the H estimates in the binned results by filename and star. All 23 bright measurements improved, with a median decrease of 97.0%. The 21 measurements on the 17 reserved detectors improved by a median of 96.6%.

**WFI01.** On those native pixels the left bow went from +0.09177 to −0.00212 DN/s per pixel. The upper-right bow went from +0.16906 to +0.00225 DN/s. These are 97.7% and 98.7% decreases in absolute contrast. Extraction at direct position (300, 2100) using the saved contamination model agreed with direct extraction from `CLEAN` within 10⁻⁷ DN/s.

**Source preservation.** We repeated the [compact-spectrum injection experiment](CROSS_ORDERS.md#validation-on-other-exposures) with the hybrid model on eight frames. Across 182 traces, the median absolute recovery errors were 0.0015% in continuum and 0.0026% in emission-line amplitude. The worst errors were 0.85% and 0.54%. Three frames also contributed training stamps. The five other frames contain 102 probes. The differential measurement uses the known spatial profile and identical noise before and after injection. It measures how the subtraction responds to adding a compact spectrum. Absolute extraction accuracy would require a separate test.

Inspect the residual and the correction near the target. Diffuse emission, very crowded fields, sources outside the colour range, missing proper motions, close pairs, saturation and badly cropped waves remain risks. Use a target exclusion mask, or choose the independent prediction when preserving extended signal is more important than a small remaining wave.

## Reproduction

`validate_cross_response.py` reproduces the earlier four-pixel comparison. The `check_cross_orders.py --method hybrid` example below exercises the current method. See `previous()` in [validate_cross_fronts.py](validate_cross_fronts.py) for the earlier hybrid model on an individual exposure.

The installed package includes `g150_cross_response_v2.npz`. To rebuild, organize the L2 inputs as `MAST_ROOT/1042/L2/` and `MAST_ROOT/1088/L2/`, using the filenames in the [training manifest](cross_response_training.csv). Set the number of workers to suit memory and I/O bandwidth. Several GB of working memory are useful for the builder.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python calibration/build_cross_response.py "$MAST_ROOT" outputs/rebuilt.npz --workers 4

python calibration/validate_cross_response.py \
  "$MAST_ROOT"/1033/L2/r0103303001001005001_0003_*_grism_cal.asdf \
  "$MAST_ROOT"/1061/L2/*1002001_000[1357]_*_grism_cal.asdf \
  --workers 4 -o outputs/comparison.csv

python calibration/check_cross_orders.py \
  data/r0103303001001005001_0003_wfi01_grism_cal.asdf \
  examples/cross_orders/gaia_dr4.csv outputs/check --method hybrid --inject
```

Use the [validation stars](cross_response_validation_stars.csv) for 1033 and 1061 and the [additional injection stars](cross_response_injection_stars.csv) for the three 1042 and 1088 injection frames. The filenames are in the [injection results](cross_response_injections.csv). The catalogue subsets are specific to those footprints. We used local Gaia DR4 astrometry and colours, supplemented with available DR3 motions in the training fields. Near-infrared coverage is incomplete. In the 1033 field we combined an IRSA cone for WFI01 and locally cached 2MASS photometry elsewhere. The online Gaia option queries DR3, so its predictions may differ from the frozen examples.

This analysis uses ESA Gaia mission data processed by the Gaia Data Processing and Analysis Consortium ([DPAC credits](https://www.cosmos.esa.int/web/gaia-users/credits)) and data products from the Two Micron All Sky Survey, a joint project of the University of Massachusetts and IPAC/Caltech, funded by NASA and NSF ([2MASS at IRSA](https://irsa.ipac.caltech.edu/Missions/2mass.html)).
