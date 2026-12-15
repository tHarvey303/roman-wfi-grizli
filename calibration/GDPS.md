# In-flight G150 validation

The [G150 example](../README.md#in-flight-g150-model) uses the [Roman SSC/IPAC GDPS release at 96ccd629](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/96ccd629ed7417dc6929f8c5077d65e2c8278fcd). The package ships the original 20261214 grism OPTMODEL and ABSFLUX files by G. Walth and V. Mehta. The vectorized evaluation follows the [GDPS detector transformations](https://github.com/RomanSpaceTelescope/GDPS_optical_model/blob/96ccd629ed7417dc6929f8c5077d65e2c8278fcd/roman_gdps_optical_model/optical_model_utils.py) and [pointing prescription](https://github.com/RomanSpaceTelescope/GDPS_optical_model/blob/96ccd629ed7417dc6929f8c5077d65e2c8278fcd/roman_gdps_optical_model/calc_pointing.py) by V. Mehta and N. Padmanabhan. The upstream Python package is needed only for the independent comparison.

## What remains after registration?

![WFI11 trace residuals and detector-by-detector tilt in two fields](gdps_shape.png)

The upper panel uses the first-spectrum quasar on WFI11 and 14 matched stars in the same detector image. We fitted pixel-integrated Gaussian profiles in 34 wavelength intervals from 1.025 to 1.875 µm. Each fit shares a centroid offset and width across an interval, with independent amplitude and sky in every row.

- The grey curve measures the quasar relative to the nearest detector column. Rounding causes a step each time the predicted position crosses half a pixel. The quicklook now uses one-pixel windows at 0.2-pixel spacing across the fractional trace and the actual wavelength edges along it. Each exposure contributes by geometric overlap, with at least half the area valid. The code propagates variances using the squared weights and then combines exposures by inverse variance. Adjacent display samples are correlated. The native spectral extraction already used fractional trace centres.
- The orange curve uses the full predicted position including local registration. The median quasar offset is +0.14 pixel. The green curve shows the median stellar residual after subtracting each star's constant offset. The band spans the 16th–84th percentiles. All 14 stars shift toward lower X from blue to red. The median change between the first and last six intervals is −0.125 pixel.

The lower panel uses five wider bands across the same range. Compare the residual X positions at 1.79 and 1.11 µm for each star, then take the median on each detector. After excluding incomplete fits and fits at a bound, 1,331 EDF-N and 1,105 PFAC spectra remain. The correlation between the 18 detector medians is 0.987. WFI11 shifts by −0.11 and −0.18 pixel across these bands. WFI03 shifts by +0.41 and +0.31 pixel.

The median absolute deviation of the middle band from the midpoint of the two outer bands is only 0.011 pixel in EDF-N and 0.015 pixel in PFAC. Most of the remaining signal is a **tilt**. The measurements alone cannot separate an error in the optical model from a wavelength-dependent PSF or centroid bias. Neither the registration nor the display applies a fitted tilt correction.

The WFI11 comparison below holds wavelength sampling and colour scale fixed. Across 1.0–1.9 µm, the difference between the floating-point prediction and the nearest detector column ranges from −0.499 to +0.499 pixel (0.277 pixel RMS). The lower panel removes that rounding step while retaining actual offsets from the predicted trace.

![Nearest detector column and fractional spatial sampling for the WFI11 quasar](gdps_sampling.png)

## Model agreement

[check_gdps.py](check_gdps.py) verifies both reference files byte for byte and checks the sky projection at WFI_CEN and for a custom aperture, including RA wrap and velocity aberration. It compares with upstream `get_beam_trace` at 25 positions per detector, 103 wavelengths and three orders across 18 SCAs. All 139,050 wavelength samples agreed on the validity mask. The maximum absolute difference in either detector coordinate was below 7 × 10⁻¹² pixel.

The implementation follows the [upstream L2 demonstration](https://github.com/RomanSpaceTelescope/GDPS_optical_model/blob/96ccd629ed7417dc6929f8c5077d65e2c8278fcd/roman_gdps_optical_model/notebooks/demo_optical_model.ipynb) and overlays GDPS SCA coordinates directly on array pixels. It includes the reference position's forward and inverse chip polynomials and the dispersed positions' forward chip polynomial. For a custom target aperture it rebuilds WFI_CEN from the V1 attitude and the 2026-10-13 SIAF. RomanCal 1.0.x uses unit aberration scale. The real-data tests used RomanCal 1.2.0. The order −1 entry has no coefficients. Zeroth-order predictions remain approximate.

## Stellar shifts and line positions

The in-flight sensitivity table covers 1.00323–1.90714 µm, ending inside the passband. To locate the throughput jumps, the optional Gaia registration starts near the predicted rows at 1.000 and 1.920 µm. We measured the differences between these rows and the observed edges across four EDF-N grism exposures in program 1042. A quadratic in the two field angles estimates each edge's position relative to its nominal row. The fit uses 1,352 measurements of 640 stars with the quality and proximity cuts in [check_gdps_stars.py](check_gdps_stars.py). Its zero point includes the mean pointing of these exposures. This is a local empirical calibration of the star measurements, separate from the published optical model. The `raw_blue` and `raw_red` columns preserve the initial offsets.

We tested these coefficients in four PFAC exposures from program 1088 with no shared Gaia IDs. Both fields cover all 18 detectors. The statistics below use accepted matches, with repeated stars across exposures. The leave-one-out residuals omit each star from the plane fit after match selection. All values are absolute X / Y offsets in detector pixels.

| Field | Detector images | Matches | Stars | Raw median | Leave-one-out median | Leave-one-out 90th percentile |
|---|---:|---:|---:|---:|---:|---:|
| EDF-N, edge training | 72 | 1,332 | 637 | 0.10 / 0.40 | 0.04 / 0.42 | 0.38 / 1.19 |
| PFAC, separate field | 72 | 1,110 | 534 | 9.04 / 9.73 | 0.06 / 0.53 | 0.49 / 1.46 |

For a separate pointing test, we fitted one translation per PFAC exposure using only WFI02, WFI07, WFI10 and WFI12. On the other 14 detectors, 844 stellar measurements gave median residuals of 0.22 / 0.50 pixel. The 90th percentiles were 0.71 / 1.38 pixels. The same saved shifts were used for a four-exposure joint extraction of the PFAC lens and its four images.

We also checked 16 previously fitted Hα, Hβ and [O III] line positions from eight galaxies with DESI or Euclid redshifts on WFI11, WFI02, WFI10 and WFI01 in EDF-N. The median absolute detector-row error was 0.52 pixel for GDPS alone and 0.53 with local registration. RMS was 1.28 and 1.15 pixels respectively. The earlier unregistered ground model gave a median of 67.29 pixels on the same lines. This small, preselected sample shares the edge-training exposures. It does not establish absolute wavelength accuracy across the focal plane.

## Flux and provenance

**The in-flight optical model is the G150 default. Science fluxes retain the CRDS 0001 response.** Gaia registration uses the shape of the in-flight response. Its overall normalization cancels in the stellar fit. To examine the 20261214 science flux scale explicitly, use `--absflux gdps`. This produces a warning and a `FLUXWARN` header.

The [20261214 ABSFLUX example](https://github.com/RomanSpaceTelescope/GDPS_optical_model/blob/96ccd629ed7417dc6929f8c5077d65e2c8278fcd/roman_gdps_optical_model/notebooks/demo_absolute_flux.ipynb) specifies a rate per wavelength but gives no numerical example of the input bin normalization. We interpret that as DN/s per nm using the file's wavelength unit. We divide the extracted DN/s by the native bin width in nm, divide by the tabulated sensitivity, then multiply by 100 for erg s⁻¹ cm⁻² Å⁻¹. Samples outside the sensitivity grid have NaN flux. Across all 18 SCAs at fixed count rate, the median ratio of this result to CRDS 0001 is 15.67, with 5th–95th percentiles of 13.89–17.30 over 1.05–1.85 µm.

The [flux check](check_gdps_flux.py) applies both conversions to the same G150 pixels of DESI 39633441204994256 from [quasar.ipynb](../quasar.ipynb). The two G150 results share the same in-flight trace, stellar offsets, dispersion solution and extracted rates.

| Measurement | Flux density (µJy) |
|---|---:|
| G150 with CRDS 0001, median over 1.30–1.65 µm | 41.5 |
| G150 with GDPS 20261214, same interval | 633.1 |
| P127 with CRDS 0001, same interval | 39.1 |
| F146 direct image | 54.7 |
| F184 direct image | 58.9 |

We also compared 180 stars on 14 SCAs from program 1088 exposure 0018 with program 1084 F158 imaging. A simple 11-pixel-wide aperture and local sky sidebands at 8–12 pixels give a check independent of Grizli's profile weights. We require at least 160 usable dispersion rows per star and a finite positive imaging measurement. The median ratio of the 1.40–1.75 µm spectral flux density to the F158 aperture measurement is **12.22** (16th–84th percentiles 11.38–13.21) for 20261214 and **0.78** (0.72–0.84) for CRDS 0001.

![Spectroscopic to imaging flux ratios for 180 PFAC stars on 14 detectors](gdps_flux.png)

The imaging check converts [Roman L3 surface brightness](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products) to µJy using the local WCS pixel area, a 12-pixel radius and a median sky annulus from 15 to 22 pixels. Bandpasses, apertures and observation dates differ. These checks identify a large scale discrepancy but cannot distinguish an input normalization convention from a problem with the reference. The CRDS scale also has residual differences. We have applied no empirical multiplier. A standard-star test with the upstream extraction convention is still needed for absolute photometry.

The primary FITS header records `OPTMODEL`, `OPTSHA`, the stellar template `REGRESP` for automatic registration and the science response `ABSFLUX` for flux-calibrated data. New measured star tables carry the optical model SHA-256. With GDPS, `REGMETH=AFFINE` records a local residual fit and `REGMETH=FIELD` a shared pointing fit. The latter uses the optical model's own detector calibration as `REGMAP`. Existing `ctx0001` solutions continue to use their separate detector maps.

## Reproduce

Run from the installed checkout. The comparison uses the upstream checkout directly, including its ASDF file.

```bash
git clone https://github.com/RomanSpaceTelescope/GDPS_optical_model.git /tmp/GDPS_optical_model
git -C /tmp/GDPS_optical_model checkout 96ccd629ed7417dc6929f8c5077d65e2c8278fcd
PYTHONPATH=/tmp/GDPS_optical_model python calibration/check_gdps.py
python -m unittest discover -s tests -v
```

For the observational checks, first run the [G150 demo](../README.md#in-flight-g150-model). Set `EDF` and `PFAC` to the programs' L2 directories and supply Gaia DR3 catalogues covering the fields. The stellar check reads 144 L2 files in total. Omit `--gaia-catalogue` to replay the saved measurements. The optional `--anchors` argument for 1042 accepts the earlier G150 `calibrator_anchors.csv` with exposure names, sky coordinates, expected wavelengths and measured detector row offsets.

```bash
out=outputs/gdps
python calibration/check_gdps_stars.py --program 1042 --data "$EDF" \
  --gaia-catalogue edfn.csv --matches "$out/edfn.csv"
python calibration/check_gdps_stars.py --program 1088 --data "$PFAC" \
  --gaia-catalogue pfac.csv --matches "$out/pfac.csv"
python calibration/check_gdps_shape.py --data "$EDF" --matches "$out/stars.csv" \
  --spectrum "$out/demo.fits" --bins 34 --output "$out/wfi11_shape.csv"
python calibration/check_gdps_shape.py --data "$EDF" --matches "$out/edfn.csv" --output "$out/edfn_shape.csv"
python calibration/check_gdps_shape.py --data "$PFAC" --matches "$out/pfac.csv" --output "$out/pfac_shape.csv"
python calibration/plot_gdps_shape.py "$out" "$out/gdps_shape.png"
```

For the flux check, run the quasar notebook with its default offsets. Set `EDF_L3` and `PFAC_L3` to the 1042 and 1084 imaging directories. With only the notebook files, omit the two optional arguments to check both grism responses and the independent prism measurement.

```bash
python calibration/check_gdps_flux.py outputs/g150.fits outputs/p127.fits \
  references/roman_wfi_grism_absflux_0001.asdf \
  --images "$EDF_L3"/*/*_270p65x58y53_f146_coadd.asdf "$EDF_L3"/*/*_270p65x58y53_f184_coadd.asdf \
  --pfac "$PFAC" "$PFAC_L3" outputs/gdps/pfac.csv --ratios outputs/gdps/flux_ratios.csv
```
