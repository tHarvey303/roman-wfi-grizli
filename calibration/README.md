# Commissioning detector maps

For the default in-flight G150 model, see [GDPS validation](GDPS.md). Use `optmodel="ctx0001"` or `--optmodel ctx0001` for the older G150 detector maps below.

For G150 bright-star subtraction, start with the [inner wings and diffuse background](CROSS_SHAPE.md), [science checks](CROSS_SCIENCE.md) and [additional fields](CROSS_FIELDS.md). Earlier calibrations cover the [wide wings](CROSS_BRIGHT.md), [halo and front correction](CROSS_FRONTS.md), [stellar spectral response](CROSS_RESPONSE.md) and [original empirical template](CROSS_ORDERS.md).

For P127, see the [proposed per-detector quadratic corrections](PRISM_QUADRATIC.md) and the [original SCA1 affine test](PRISM_SCA1.md). Both experiments leave the package defaults unchanged.

These are empirical corrections for the first-order traces from `roman_wfi_*_optmodel_ctx0001.yaml` on RomanCal 1.2.0 data in `roman_0104.pmap`. The two modes have separate fits. The map is opt-in. The [package README](../README.md#register-a-field-using-other-detectors) shows how to use it.

## Construction

Program 1042 provided four EDF-N grism exposures and four prism exposures, each covering all 18 SCAs. We propagated Gaia DR3 positions to the exposure epoch. The stellar search starts at an approximate field position using the L2 detector-to-V2/V3 transform, an empirical origin of (1692, −1022) arcsec and a −60° rotation into WFI field coordinates. The origin estimates the pointing convention to within the search window. The fitted planes absorb remaining scale, orientation and zero-point differences. This follows the focal-plane convention in [roman_disperser](https://github.com/roman-grs-pit/roman_disperser).

At the first-order reference wavelength, evaluate the optical model at the ideal field coordinates and subtract its prediction at the raw detector position. Fit the remaining observed offsets with one affine plane per SCA and one translation per simultaneous exposure. The four translations sum to zero. Iterative reweighting limits the influence of bad matches. Only the detector planes and their training footprints are reused. The map adds a translation to the curved trace at all wavelengths. It leaves dispersion and curvature unchanged.

The training fit used 1,240 G150 and 1,346 P127 measurements. The candidate search uses a 60-pixel X and 85-pixel Y margin around the angular prediction. The field workflow accepts prism blue-edge scores of at least four before testing spatial agreement. Each calibration or validation SCA needs five consistent stars. The shared fit on new data can pool fewer stars per detector.

## Independent transfer check

We searched a separate field in program 1088 using the angular prediction to center the search. No validation Gaia ID occurred in the corresponding training sample. For each tested SCA, the shift came entirely from other detectors in that exposure. A separate local fit on the test SCA identified coherent stellar matches for scoring. There was no cut on the prediction error being tested.

All entries below are absolute X / Y errors in detector pixels. The first four columns of errors are medians. Stars repeat across exposures.

| Mode | Uncorrected | Map | Map + shift | Map + shift + rotation | 90th percentile with shift |
|---|---:|---:|---:|---:|---:|
| G150 | 34.03 / 115.50 | 4.25 / 9.40 | 0.20 / 0.54 | 0.20 / 0.55 | 0.52 / 1.71 |
| P127 | 34.86 / 103.00 | 11.28 / 10.68 | 0.18 / 0.68 | 0.18 / 0.70 | 0.53 / 1.89 |

- G150 had 1,006 measurements of 529 stars in four exposures. Of 72 detector images, 71 had enough matches to score.
- P127 had 2,039 measurements of 572 stars in twelve exposures. Of 216 detector images, 182 had enough matches to score.
- All 18 detectors contributed in each mode. The test measures accuracy on selected matches. It does not estimate blind recovery or establish absolute wavelengths. Some individual prism errors exceeded six pixels. Check line positions independently and inspect extrapolation flags.

The example ECSV files use simultaneous measurements from WFI02, WFI07, WFI10 and WFI12. None of the demo science detectors entered those pointing fits. The quasar field was used to train the static maps. All quasar runs use the median of six compact Gaussian centroids in program 1042 F062, F146 and F184 images (ICRS 268.57510476°, +64.84913012°). The default translations preserve the previous detector positions at the OPTMODEL reference wavelengths of 1.55 µm for G150 and 1.20 µm for P127.

## Reproduce

Run from the installed checkout. Supply the program-specific L2 directories, both commissioning ABSFLUX files and local Gaia DR3 catalogues covering the fields. These commands read 144 EDF-N and 288 PFAC detector files. The check uses the installed maps. Compare the rebuilt file to `src/roman_wfi_grizli/references/field_maps.yaml` before using a new calibration.

```bash
python calibration/build_maps.py --data /path/to/1042/L2 --references references \
    --gaia-catalogue edfn.csv --matches training.csv --output rebuilt.yaml
python calibration/check_transfer.py --data /path/to/1088/L2 --references references \
    --gaia-catalogue pfac.csv --matches validation.csv --output residuals.csv
```

To repeat the numerical fits from saved candidates, use only `--matches` and `--output` with each script. Rebuilding the maps can change their fingerprint. Remeasure the field solutions if the calibration changes.
