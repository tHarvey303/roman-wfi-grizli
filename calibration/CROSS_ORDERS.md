# Original G150 cross-order template

These results describe `--method empirical`. See [the chromatic model](CROSS_RESPONSE.md) for the catalogue prediction and hybrid fit. The example catalogue now includes colours, so select `empirical` explicitly to reproduce the original model.

[Run the example](../README.md#model-bright-star-cross-orders) · [Edge measurements](cross_orders_edges.csv) · [Injected spectra](cross_orders_injections.csv)

This experimental correction estimates the broad waves around bright stars on **individual L2 rate images**. Each exposure gets its own fitted model. The correction leaves the original ASDF, trace calibration, sky and ordinary dispersed spectra available for extraction.

![Program 1033 WFI01 at a shared intensity scale before subtraction, fitted light, and after subtraction](../examples/cross_orders/wfi01.png)

The display uses 4 × 4 pixel bins, a small smoothing kernel and a common sky level for the original and residual. The FITS arrays are full resolution. The dark horizontal band marks excluded data. The narrow bright vertical structures include ordinary spectra that the fit aims to preserve.

## What makes the waves

The two diffractive surfaces of the Roman grism can diffract light into different orders, giving broad cross-order images. See [Gong et al., section 6](https://ntrs.nasa.gov/citations/20210010853). The model here measures the repeating pattern in flight data. Its two components describe the lower bow and upper fan near the GDPS order 0 and order 1 predictions, respectively. These labels do not identify a unique pair of diffraction orders. Other broad light from the star, including scattered light, can enter the template.

The [1033 exposure](https://stpubdata.s3.amazonaws.com/roman/public/1033/L2/r0103303001001005001_0003_wfi01_grism_cal.asdf) illustrates why the search extends beyond the SCA. The upper-right arc matches a star whose undispersed position lies about 527 pixels above the detector. A catalogue restricted to the WFI01 footprint would miss it.

| Bow in WFI01 | Gaia source ID | G | Direct X, Y (pixels) | Edge before (DN/s) | Edge after (DN/s) | Decrease in absolute contrast |
|---|---|---:|---:|---:|---:|---:|
| Left | 1441079317287477760 | 12.37 | 622, 3322 | 0.09177 | 0.00253 | 97.2% |
| Upper right | 1441063855405214080 | 10.56 | 3924, 4615 | 0.16906 | 0.00235 | 98.6% |

These are measurements on columns omitted during a separate fit. The figure uses all eligible pixels. The percentages measure the local brightness step across each edge. They say little about the integrated flux of the whole fan.

## Model construction

1. **Find possible parent stars.** Propagate Gaia positions to the exposure epoch using proper motions, then apply the L2 GWCS. The default uses G < 14 and a 2200-pixel margin around the detector. There is no RUWE cut, so bright binaries can contribute. The optional online DR3 query returns at most 2000 stars. An incomplete catalogue or missing proper motion can leave an arc unmodelled.
2. **Predict the geometry.** Use the [in-flight G150 model](GDPS.md) at 1.50 µm to locate orders 0 and 1. Where necessary use a nearby reference SCA within the GDPS distortion domain. The template coordinates remove trace tilt and normalize the order spacing to 1350 pixels, with small empirical corrections for transverse stretch and tilt. When just one anchor is available, estimate the missing one from the first-order direction or a nominal separation and field tilt. Skip positions without a usable projection.
3. **Learn one template.** [Six program 1088 exposures](cross_order_stars.csv) of three bright stars on WFI04, WFI11 and WFI15 provide twelve half-images. [The builder](build_cross_orders.py) takes 4 × 4 pixel medians, estimates an outer sky level and median-filters along X to suppress narrow traces. It aligns and folds the wings, normalizes each component independently and takes the median across the stack. The packaged reference is smoothed, nonnegative and tapered at its boundaries.
4. **Fit each exposure.** Exclude pixels with nonzero DQ, nonfinite rates or errors, nonpositive errors and any user mask. A cell needs at least eight good pixels. Within each component fit a bounded affine warp and amplitude together with a nuisance sky plane using robust Cauchy weights. Omit the central 85 template pixels on each side. Check edge contrast with 96-pixel differences on a separate sampling grid and evaluate residuals on another grid. The sky plane stays out of the model. Iterate over overlapping stars twice and taper the prediction to zero within 18 template pixels of the parent axis.
5. **Refine the brightness.** By default, take local medians along the predicted ridge from bands 16–32 detector pixels away on either side in X. Limit the update using the fitted template and favour the template at low signal or where samples are missing. Use `--fixed-shape` to skip this step. Interpolate the final model back to native detector pixels, then subtract it once.

### Reading the product

Pass the primary FITS image to `roman-wfi-extract --contamination` with the original L2 file. Alternatively, work directly with the `CLEAN` extension. Both are in DN/s. Do not subtract the model twice. `VALID` records which pixels could contribute to the estimate. The model also predicts through gaps. Keep the original ERR and DQ when analysing the result.

The `STARS` extension lists candidates brightest first. All pixel coordinates are zero-based. The suffixes `0` and `1` identify the bow and fan.

| Field | Interpretation |
|---|---|
| `star`, `g_mag`, `ra`, `dec`, `epoch` | Gaia ID, G magnitude and propagated coordinates in degrees at the observation epoch |
| `x,y`, `x0,y0`, `x1,y1` | Direct position and the two template anchors before the residual fit |
| `used0`, `used1` | Only accepted components enter the model |
| `amp0`, `amp1` | Fitted rates in DN/s per unit template, before local refinement. Ignore rejected fits |
| `score0`, `score1` | Robust contrast scores. Correlated samples prevent interpreting these as Gaussian significances |
| `frac0`, `frac1` | Ratio of median absolute residual to median absolute sky-subtracted signal with a noise floor, before refinement |
| `warp0`, `warp1` | Additive offsets in template pixels followed by four linear terms per 600 pixels in row-major order |

## Validation on other exposures

The four test exposures are separate from the six template inputs. WFI04 in program 1088 includes one of the same stars at another position. We inspected the example and used the WFI01 injection test to select the local sampling distance. These checks are development measurements on a small sample.

**Hidden columns.** [The check script](check_cross_orders.py) excludes eight columns out of every 64 from all stages of fitting, including local refinement. On those columns it measures the difference between the median rates 15–65 template pixels inside the leading bow and 30–80 pixels outside. The aperture uses the pre-fit projection and a fixed approximate edge from the template stars. Take the median across at least 20 usable columns in the wings. Compare absolute contrast before and after each fit, then take the median fractional decrease across bows.

| Program | Detector | Measurable bows | Accepted bows | Improved among accepted | Median decrease |
|---|---|---:|---:|---:|---:|
| 1033 | WFI01 | 7 | 6 | 6 | 87.5% |
| 1042 | WFI08 | 6 | 6 | 6 | 75.9% |
| 1042 | WFI15 | 7 | 7 | 6 | 84.9% |
| 1088 | WFI04 | 7 | 5 | 5 | 88.8% |
| All | | 27 | 24 | 23 | 85.1% |

The [full table](cross_orders_edges.csv) includes rejected predictions. The G = 13.81 WFI15 bow near (1842, 486) went from +0.00372 to −0.00468 DN/s. Several other residuals also changed sign. Nearby stars, overlapping apertures and ordinary spectra affect these measurements. The statistic tests the leading edge of component 0 only.

**Artificial spectra.** Inject sloped, pixel-integrated Gaussian traces with transverse σ = 1.2 pixels across the bows. Use a continuum of 0.25 DN/s per row and a Gaussian emission line with peak excess 1.5 DN/s and σ = 2 rows. Refit the entire detector with all probes present. Measure the difference between the two cleaned images with the known profile and a free sky per row. The [reported ratios](cross_orders_injections.csv) are recovered over injected amplitude. No extra noise is added.

| Detector | Probes | Median absolute continuum error | Worst continuum error | Median absolute line error | Worst line error |
|---|---:|---:|---:|---:|---:|
| WFI01 | 31 | 0.051% | 0.56% | 0.037% | 0.55% |
| WFI08 | 21 | 0.097% | 1.67% | 0.022% | 0.32% |
| WFI15 | 29 | 0.032% | 1.08% | 0.045% | 0.25% |
| WFI04 | 24 | 0.620% | 1.40% | 0.080% | 0.62% |
| All | 105 | 0.179% | 1.67% | 0.046% | 0.62% |

This differential test isolates how much the model changes in response to a compact spectrum. It cannot measure existing residual contamination, errors in the source profile or throughput for extended targets. Mask extended emission during fitting and inspect both the model and residual at the target. Sharp edges, blends, saturated pixels and the protected parent cores can leave structure. Model uncertainty is absent from the extraction errors.

**Extraction check.** At direct position (300, 2100) in WFI01, the trace crosses the left wave. Grizli extraction with the saved model agreed with extraction from `CLEAN` to within 10⁻⁷ DN/s in rate, using the same trace, ERR and DQ.

## Reproduce the checks

Install the package and run from the repository root. Put the [WFI01 L2 file](https://stpubdata.s3.amazonaws.com/roman/public/1033/L2/r0103303001001005001_0003_wfi01_grism_cal.asdf) in `data/`. The example uses a [local Gaia DR4 subset](../examples/cross_orders/gaia_dr4.csv). The [Gaia DR3 check catalogue](../examples/cross_orders/gaia_dr3_checks.csv) covers just the selected candidates in the other three exposures. The filenames are listed in the [edge table](cross_orders_edges.csv).

```bash
python calibration/check_cross_orders.py \
  data/r0103303001001005001_0003_wfi01_grism_cal.asdf \
  examples/cross_orders/gaia_dr4.csv outputs/check --inject

python calibration/check_cross_orders.py \
  data/r0104206003001004004_0001_wfi08_grism_cal.asdf \
  examples/cross_orders/gaia_dr3_checks.csv outputs/check --inject
```

The packaged template is ready to use. To rebuild it from the [six 1088 ASDF files](cross_order_stars.csv), place them in one directory and run the builder with that directory as its first argument. The positions in this list are Gaia DR3 coordinates already propagated to each observation epoch.

```bash
python calibration/build_cross_orders.py /path/to/1088/L2 outputs/g150_cross_orders_v1.npz
```

This work uses data from the ESA Gaia mission processed by the Gaia Data Processing and Analysis Consortium (DPAC). See [Gaia data credits](https://www.cosmos.esa.int/web/gaia-users/credits).
