# Roman WFI spectra with Grizli

Extract a 1D spectrum and its 2D trace at a known position in Roman WFI grism (G150) or prism (P127) Level 2 rate images. Combine exposures of the same disperser, including different roll angles, and inspect both dispersers in one quicklook.

**G150 defaults to the in-flight GDPS optical model.** P127 uses the commissioning model. [Run the example](#in-flight-g150-model) · [See the validation and residual tilt](calibration/GDPS.md)

**Bright arcs crossing a grism spectrum?** [Fit and subtract stellar cross orders](#model-bright-star-cross-orders) in each G150 exposure.

## Workshop demos

**New to slitless spectroscopy?** Start with [Your first Roman spectrum](first_spectrum.ipynb). Follow one sky position from a MAST search through stellar registration to a 2D trace and 1D spectrum. Then fit a bright neighbour and check which part of the spectrum changes. The example uses one G150 exposure (about 215 MB) and a small Gaia DR3 catalogue. Replace one cell to try your own G150 or P127 file.

[See the trace check](examples/first_spectrum/registration.png) · [Compare the two extractions](examples/first_spectrum/comparison.png)

For multiple exposures or a crowded field, continue with these examples.

1. [Extract a Roman quasar](quasar.ipynb) combines four grism and prism exposures (about 850 MB) and plots Hβ and [O III]. Set `compare_gaia = True` to see the Gaia and supplied offsets side by side for the first exposure of each disperser. The extraction keeps the supplied offsets. In our test the second prism exposure yielded only four consistent Gaia matches.
2. [Separate the PFAC lens and four lensed images](lens.ipynb) fits five overlapping spectra with bundled stellar matches or fresh Gaia measurements. It also shows how to select neighbours from a catalogue and inspect `order_mask`. Run the [Python script](lens.py) for the five spectra and [summary plot](examples/pfac_lens/preview.png).

## Install

The package accepts Python 3.11–3.15 and NumPy 1.26 or 2.x. Python 3.13 and newer require NumPy 2.x. The example below uses Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab first_spectrum.ipynb
```

With uv, use `uv sync --python 3.15 --extra notebook` and then `uv run --extra notebook jupyter lab first_spectrum.ipynb`. For the command-line tools alone, use `python -m pip install .`.

Grizli and some dependencies may build from source. On Python 3.15, you may need C and C++ compilers and development headers for HDF5, JPEG and zlib. See the [h5py build instructions](https://docs.h5py.org/en/stable/build.html#source-installation) and [Grizli installation guide](https://grizli.readthedocs.io/en/stable/grizli/install.html).

The extraction uses Grizli's optimal weighting with Roman's own trace and wavelength model.

## In-flight G150 model

The package includes the [SSC/IPAC GDPS December 14 optical model and ABSFLUX](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/96ccd629ed7417dc6929f8c5077d65e2c8278fcd/roman_gdps_optical_model/config). The in-flight model sets G150 trace geometry and dispersion in all APIs, the command line and the notebooks. P127 retains `ctx0001`. For G150 simulations without L2 pointing metadata or offsets measured against the ground model, select `optmodel="ctx0001"` or `--optmodel ctx0001`. A YAML path still selects a custom model.

**Flux calibration is separate.** For G150 the stellar fit uses the shape of the GDPS response. The default `--calibrate-flux` retains the CRDS 0001 science flux scale. The bundled 20261214 response gave a much higher continuum than both P127 and imaging in the [quasar check](calibration/GDPS.md#flux-and-provenance). Use `--absflux gdps` only to investigate that scale. Both G150 responses work offline.

With the [first-spectrum](first_spectrum.ipynb) exposure staged locally, the following commands predict a trace, measure Gaia stars from the supplied catalogue and check nearby sources.

```python
from roman_wfi_grizli import find_contaminants, get_trace, measure_gaia_stars

filename = "data/r0104206003001004001_0001_wfi11_grism_cal.asdf"
sky = (267.97186223, 64.81190427)
raw = get_trace(filename, *sky)
stars = measure_gaia_stars(filename, catalogue="examples/first_spectrum/gaia_dr3.csv")
x, y, wave, (dx, dy) = get_trace(filename, *sky, registration_stars=stars, return_offset=True)
print(f"Target shift   DX={dx:+.3f}, DY={dy:+.3f} pixels")
hits = find_contaminants(filename, *sky, "examples/first_spectrum/sources.csv",
                         registration_stars=stars)
```

For a flux-calibrated joint extraction and quicklook, run from the checkout.

```bash
mkdir -p outputs/gdps
roman-wfi-extract data/r0104206003001004001_0001_wfi11_grism_cal.asdf \
  --sky 267.97186223 64.81190427 --calibrate-flux \
  --gaia-catalogue examples/first_spectrum/gaia_dr3.csv \
  --save-registration-stars outputs/gdps/stars.csv \
  --catalogue examples/first_spectrum/sources.csv -o outputs/gdps/demo.fits
roman-wfi-quicklook outputs/gdps/demo.fits --redshift 1.2262 --feature 1.4614 \
  -o outputs/gdps/quicklook.png
```

GDPS projects the sky about WFI_CEN using the L2 pointing and velocity aberration. The code uses the GWCS for the direct position and to convert `--xy` to sky coordinates. Each dispersed sample includes its detector's distortion. Orders 0, 1 and 2 cover 9000–20000 Å. Outside the GDPS 1000-pixel margin, detector positions are undefined. Such trace samples have NaN coordinates and `clip=True` discards them. Sources with undefined direct GDPS positions are skipped in catalogue searches.

**Remeasure stellar offsets when changing models.** New stellar tables record `optmodel_sha256`, required for GDPS replay. Use the same model for registration, overlap checks and extraction. With GDPS, local registration fits an affine plane and `register_field` fits a shared pointing shift. G150 already includes detector distortion. Use `ctx0001` for the older [stellar matches](examples/pfac_lens/stars.csv) and [commissioning maps](calibration/README.md). Manual `--trace-offset` values are model-specific and cannot be checked automatically.

On WFI11 the demo matched 14 stars and shifted the target by −0.86 pixels in X and +0.20 in Y. Pointing offsets in other exposures exceeded ten pixels. The [trace shape check](calibration/gdps_shape.png) shows a small residual tilt that varies with detector. Registration translates the trace at all wavelengths. Check independent lines before interpreting wavelengths.

## Predict a trace from sky coordinates

`get_trace` works offline with a calibrated Level 2 ASDF file. It selects GDPS for G150 and `ctx0001` for P127.

```python
from roman_wfi_grizli import get_trace

filename = "data/r0108801001001011001_0018_wfi04_grism_cal.asdf"
xpix, ypix, wave = get_trace(filename, 264.403222, 72.9627402)
```

Give RA and Dec in ICRS degrees. The arrays contain zero-based detector X, Y and wavelength in Å. First order is the default. G150 supports orders 0, 1 and 2. P127 supports order 1. Pass `wavelength=[15207.0]` to evaluate a specific wavelength.

```python
# Keep only the second-order samples that land on this detector.
x2, y2, wave2 = get_trace(filename, 264.403222, 72.9627402, order=2, clip=True)
```

By default the arrays span the full model grid. The direct position can lie outside the detector if the dispersed trace intersects it. Such positions require WCS extrapolation and generate a warning. Use `allow_off_detector=False` for the strict direct-position check. Clipping uses pixel edges and preserves wavelength order.

For [stellar registration](#stellar-registration), pass `registration_stars="examples/pfac_lens/gdps/stars.csv"` for this exposure or measure new matches with `measure_gaia_stars`. Add `return_offset=True` to get the applied `(dx, dy)` as a fourth result, even if clipping removes some or all samples. With no registration the shift is `(0., 0.)`.

## Find and fit contaminating sources

Use the [PFAC catalogue](examples/pfac_lens/components.csv) and [stellar matches](examples/pfac_lens/gdps/stars.csv) with the exposure above.

```python
from roman_wfi_grizli import find_contaminants

hits = find_contaminants(
    filename, 264.403222, 72.9627402, "examples/pfac_lens/components.csv",
    orders=(0, 1, 2), padding=14, registration_stars="examples/pfac_lens/gdps/stars.csv",
)
print(hits["id", "order", "min_sep_px", "wave_lo", "wave_hi"])
```

Supply a CSV or Astropy table with `ra,dec` and an optional `id` or `name`. Include surrounding sources even when their direct positions fall outside the detector. Omit `orders` to search all orders supported by the disperser. The search excludes the target's first order at matching coordinates. Use `target_id` for a catalogue position that differs slightly. Keep the target in the catalogue to check its other orders.

Each result covers a contiguous set of complete detector rows where both trace centres land on the chip within `padding` pixels of each other in X. The table gives the catalogue row `index`, inclusive `row_lo,row_hi`, minimum separation, and two wavelength intervals in Å. Read `wave_lo,wave_hi` on the target grid and `source_wave_lo,source_wave_hi` on the contaminant grid. Check `off_detector` and `reg_extrapolated` for extrapolation at the contaminant. These are geometric predictions. Brightness, PSF wings and detector masks also affect the measured contamination.

To select and fit first-order neighbours independently in each exposure, run from the checkout after staging the lens data.

```bash
mkdir -p outputs
roman-wfi-extract data/r0108801001001011001_0018_wfi04_grism_cal.asdf \
  --sky 264.403222 72.9627402 --catalogue examples/pfac_lens/components.csv \
  --registration-stars examples/pfac_lens/gdps/stars.csv --half-width 14 \
  -o outputs/lens_auto.fits
```

`--catalogue` takes a list of candidates for one `--sky` target. It uses the [component profile columns](#joint-extraction-of-nearby-sources) where present, including for a unique target match. `--sigma` overrides the target width. The default search distance is the sum of the aperture and background half-widths. Set `--catalogue-padding` to change it, or `--target-id` to identify the target. For a deep field, preselect plausible contaminants by brightness before fitting. Use `--components` for separate spectra and covariance for a fixed group.

**Orders 0 and 2 are flagged only.** Registration transfers the first-order shifts to these orders approximately. Their throughput needs independent calibration before flux subtraction. In each native `SPECTRUM`, `order_mask` uses bits 1, 2 and 4 for overlaps with orders 0, 1 and 2 respectively. For example, `(order_mask & 5) != 0` selects bins with a predicted zeroth- or second-order overlap. These flags describe the input geometry and leave the rates and coadd weights unchanged.

## PFAC lens demo

The [20-exposure comparison figure](examples/pfac_lens/full_stack.png) shows the Roman F184/F158/F106 direct image, the G150 field with Hβ and [O III] marked, and separate 2D and 1D spectra for images A–D. It uses additional imaging and a refined lens profile for each dither. The [four-exposure demo](examples/pfac_lens/preview.png) below illustrates registration and neighbour subtraction on a smaller download.

From the installed checkout, run the script or open `jupyter lab lens.ipynb` for a walkthrough.

```bash
python lens.py
```

The script downloads four G150 exposures from program 1088 (about 855 MB) into `data/` and stages the bundled optical model and science flux response in `references/`. To use existing files, pass `--offline --data-dir PATH_TO_L2 --reference-dir PATH_TO_REFERENCES`. The output directory defaults to `outputs/lens/`. Use `--output-dir` to keep another run or `--overwrite` to replace the demo products.

To measure the stars yourself, set `use_gaia = True` in the notebook or run the following command. This writes the new matches to `outputs/lens-gaia/gaia_stars.csv`. For an offline run with locally staged exposures and references, substitute `--offline --gaia-catalogue field.csv` for `--gaia`.

```bash
python lens.py --gaia --output-dir outputs/lens-gaia
```

- **Stellar registration** defaults to [77 accepted matches](examples/pfac_lens/gdps/stars.csv) from 43 distinct Gaia DR3 stars across four dithers. Their offsets were measured against the in-flight model on RomanCal 1.2.0 data in `roman_0104.pmap`. The bars show the leave-one-star-out RMS in X and Y. The lens lies outside the stellar convex hull in three exposures.
- **Joint extraction** fits the [lens and images A–D](examples/pfac_lens/components.csv) plus sky on each detector row. Inspect `lens.png`, the five `g150_*.fits` spectra and `g150_component_covariance.fits`. In the figure, follow image B's [O III] λ5007 from 1.5159 µm on B's wavelength scale to about 1.5022 µm on the lens scale. The lens and B share pixels there, so use caution interpreting any apparent foreground line. An unmodelled trace remains near −18 pixels.

## Get the data

1. **Find exposures.** Search the [MAST Roman WFI portal](https://mast.stsci.edu/search/ui/) by sky position or program. Select Level 2 products ending in `_grism_cal.asdf` or `_prism_cal.asdf` for the individual detectors that cover your target. The `_wcs.asdf` sidecars can help check coverage. For scripted discovery, MAST documents Roman queries with `astroquery.mast.MastMissions`. [Roman Archive Quick Start](https://outerspace.stsci.edu/spaces/Roman/pages/473858394/Quick+Start+Guide)
2. **Stage the selected files.** Use the MAST download links or anonymously copy the product keys from the public S3 archive. Any equivalent local copy of a supported Level 2 file works. [Roman cloud access](https://roman-docs.stsci.edu/data-handbook/accessing-wfi-data/the-roman-archive-in-mast/cloud-access)
3. **Get the spectroscopic references.** The default G150 files are included in the package. Stage the CRDS response for P127. ABSFLUX is required for Gaia trace measurements and for flux calibration. Other count-rate extractions can omit it. The download helper stages the default files for each mode. Pass `--optmodel` and `--absflux` to select other compatible reference files. [Roman spectroscopic reference products](https://roman-docs.ipac.caltech.edu/data-handbook/roman-wfi-data-pipelines/roman-wide-field-spectroscopy-pipelines/calibration-data-pipeline)

Copy a product from S3 with the AWS CLI, putting the program number and filename in the URI:

```bash
mkdir -p data
aws s3 cp --no-sign-request 's3://stpubdata/roman/public/PROGRAM/L2/FILENAME_cal.asdf' data/
```

Or download from Python using the public S3 URI or a direct HTTPS download URL. Reference downloads only need to be done once per disperser.

```python
from roman_wfi_grizli.download import download, download_references

download("s3://stpubdata/roman/public/PROGRAM/L2/FILENAME_cal.asdf",
         "data/FILENAME_cal.asdf")
download_references("G150", "references", calibrate_flux=True)
download_references("P127", "references", calibrate_flux=True)
```

## Extract and plot

`RA_DEG` and `DEC_DEG` are ICRS degrees at the exposure epoch. Run one extraction per disperser. Give each measured trace translation in the input exposure order.

```bash
mkdir -p outputs
roman-wfi-extract data/FILENAME_grism_cal.asdf \
  --sky RA_DEG DEC_DEG --trace-offset DX DY \
  --reference-dir references --calibrate-flux -o outputs/g150.fits

roman-wfi-extract data/FILENAME_prism_cal.asdf \
  --sky RA_DEG DEC_DEG --trace-offset DX DY \
  --reference-dir references --calibrate-flux -o outputs/p127.fits

roman-wfi-quicklook outputs/g150.fits outputs/p127.fits -o outputs/quicklook.png
```

- **Trace registration.** `--trace-offset` adds `DX DY` to the dispersed trace in detector pixels. You can omit it for an initial check. The commissioning models can predict traces many pixels from their measured locations. Check the 2D trace and estimate offsets from nearby stellar traces or an independent wavelength reference before interpreting a spectrum. The [first spectrum notebook](first_spectrum.ipynb) measures offsets from stars. The [quasar notebook](quasar.ipynb) supplies offsets specific to its exposures. Use `--xy X Y` for a known zero-based **undispersed** detector position, once per exposure.
- **Contamination.** `--contamination` subtracts a detector-aligned rate model in DN/s. `--neighbor-profile` instead fits a single neighboring trace jointly when given its detector-aligned profile fractions. Supply one FITS model or profile per exposure. The aperture and sidebands must cover enough of the neighbor to constrain it. Direct imaging is optional and can help identify neighbors.
- **Quicklook.** The 2D strip uses the 1D wavelength grid, including the variable prism bin widths. Every 0.2 pixel across the trace it displays a one-pixel window weighted by fractional overlap. Wavelength bins also use fractional overlap. A window needs at least half its area covered by valid data. Exposures combine with propagated inverse-variance weights. Adjacent display samples are correlated. The science extraction and FITS cutouts retain native pixels. Use `--image F146 path/to/mosaic.asdf` or a celestial WCS FITS image for a cutout, `--feature` to select a zoom center in µm, and `--redshift` to mark candidate lines at a known redshift. The compass gives the blue-to-red dispersion direction in degrees east of north.

Run either command with `--help` for aperture, masking, and display options.

## Model bright-star cross orders

Predict the broad waves around bright stars from Gaia colours, optional 2MASS photometry and the G150 optical model. The correction runs separately for each L2 exposure. The original ASDF, trace calibration and stellar registration stay unchanged.

For stars brighter than about H = 8.7 the photometric model also predicts extended light above and below the bows. The inner wings have separate left and right profiles that depend on stellar colour and field position. See the [new 30-frame comparison](calibration/CROSS_SHAPE.md), [six examples](examples/cross_orders/shape.jpg) and [spectral recovery tests](calibration/CROSS_SCIENCE.md). Strong residuals can remain near the stellar spectrum and along sharp fronts.

![WFI01 and three details showing the original rates, revised model, previous residual and revised residual](examples/cross_orders/wfi01_fronts.png)

The [earlier halo and front validation](calibration/CROSS_FRONTS.md) compares [10 detectors from a new pointing](examples/cross_orders/heldout_1033.jpg), [8 frames from repeat fields](examples/cross_orders/heldout_1061.jpg) and [9 examples of light from off-detector stars](examples/cross_orders/heldout_halos.jpg).

Run this example with the [program 1033 L2 file](https://stpubdata.s3.amazonaws.com/roman/public/1033/L2/r0103303001001005001_0003_wfi01_grism_cal.asdf) in `data/`. The small [Gaia DR4 and 2MASS catalogue](examples/cross_orders/gaia_dr4.csv) includes the upper-right parent star 527 pixels above the detector and the source of the lower glow about 1,765 pixels below it.

```bash
roman-wfi-cross-orders data/r0103303001001005001_0003_wfi01_grism_cal.asdf \
  --gaia-catalogue examples/cross_orders/gaia_dr4.csv --method hybrid \
  --preview -o outputs/cross_orders
```

| `--method` | How the light is estimated |
|---|---|
| `auto` (default) | Uses `hybrid` when stellar colours or infrared photometry are available, otherwise `empirical` |
| `predict` | Predicts bows, order-two halos and extended wings from the catalogue and pointing |
| `hybrid` | Fits alignment and brightness, refines sharp fronts using nearby columns and corrects diffuse residuals around bright stars |
| `empirical` | Fits the [original template](calibration/CROSS_ORDERS.md) directly, using Gaia only for positions and selection |

For another field, use `--gaia` for a Gaia DR3 query and optionally add `--twomass` for an IRSA query. For offline use, supply a [Gaia table](#measure-stars-from-gaia-dr3) covering at least 0.28° around each detector centre. Include `bp_rp` or both Gaia BP and RP magnitudes. Add pre-matched 2MASS Vega magnitudes `j_m,h_m,k_m` or pass a separate point-source table via `--twomass-catalogue`. Two infrared bands suffice without a Gaia colour. Check `sed_source` for skipped or Gaia-only stars. Pass multiple ASDF files for one FITS per exposure. The default search uses G < 14. Change it with `--max-mag`.

The primary FITS image is the contamination in DN/s. `CLEAN` contains the original rate minus that model, `VALID` flags pixels eligible for fitting and `STARS` lists the stars and diagnostics. Check `used_wide` for the bright-star extension and `pm_missing` for G < 12 stars retained at catalogue positions when proper motion is unavailable. In hybrid mode `PREDICT` holds the independent catalogue prediction. To extract from the original L2 file, pass its model once via `--contamination`. Repeat the option in exposure order for multiple inputs.

```bash
roman-wfi-extract data/r0103303001001005001_0003_wfi01_grism_cal.asdf \
  --sky RA_DEG DEC_DEG \
  --contamination outputs/cross_orders/r0103303001001005001_0003_wfi01_grism_cal_cross_orders.fits \
  -o outputs/spectrum.fits
```

For science extraction, add `--protect RA_DEG DEC_DEG --protect-radius 8` to the **cross-order command** before passing its model to the extractor. Repeat `--protect` for several targets. These coordinates are in degrees at the exposure epoch. Protection follows the in-flight G150 first order, including both ends, with no registration offset or proper-motion correction. All requested traces must intersect each input detector. Use a custom `--mask` for registered traces, uncertain positions or extended sources. Both exclusions apply when supplied together.

The optional `--background` estimates the absolute sky from the corrected exposure and writes a separate `SKY` image. The primary contamination model and `CLEAN` are unchanged. Use `CLEAN - SKY` for a sky-subtracted view. This step can absorb real diffuse light and uses the detector pixels even with `--method predict`.

If repeated sloping ridges remain near a dominant star, try `--residual-star SOURCE_ID` in a separate output directory. Use the **bright contaminating star's** identifier from `STARS`, with `used_inner` true. This experimental option fits one star in adaptive hybrid mode. Protect the science target and compare the spectrum with the standard fit. In Python the equivalent is `residual_star="2161688071217418240"` for program 1033 WFI08. See the [ridge comparisons and limitations](calibration/CROSS_SHAPE.md#recurring-ridges).

In Python, `result.model` can go directly into the low-level extractor's `contamination` argument. `result.cleaned` already includes the subtraction.

```python
from roman_wfi_grizli import model_cross_orders

result = model_cross_orders(
    "data/r0103303001001005001_0003_wfi01_grism_cal.asdf",
    catalogue="examples/cross_orders/gaia_dr4.csv",
    method="hybrid",
    background=True,
)
print(result.stars[result.used]["star", "g_mag", "sed_source", "used0", "used1", "used2"])
correction = result.model - result.prediction
sky_subtracted = result.cleaned - result.sky
```

`used2` marks diffuse light anchored on order two. A star can contribute even when both `used0` and `used1` are false. `used_inner` marks the signed inner-wing calibration. See the [spectral model](calibration/CROSS_RESPONSE.md) and [halo and front correction](calibration/CROSS_FRONTS.md).

**Check the residual near your target.** The adaptive fit can absorb extended emission and perturb narrow spectra near bright fronts. In Python pass `protect=[(ra_deg, dec_deg)]`, `protect_radius=8.` or a boolean `mask=`. Core masks limit flux loss. Wider masks can leave larger residuals across sharp fronts. In hybrid mode `--fixed-shape` or `adaptive=False` skips local refinement while retaining alignment and gain fits. Keep the L2 DQ and ERR arrays. The fit does not recover saturated pixels or propagate model uncertainty.

## Stellar registration

Choose one of `--gaia`, `--gaia-catalogue FILE`, `--registration-stars CSV`, `--field-registration ECSV` or a manual `--trace-offset`. Each works with `--sky`, `--xy` and `--components`. Only `--gaia` queries the archive.

### Preview the shift at your target

The stellar fit varies across the detector. Use `get_trace_offset` to evaluate it at your target before extracting a spectrum. Positive DX and DY move the trace towards larger detector X and Y. The extractor prints the signed shift for each requested target or component in each exposure and records it in the `SPECTRUM` header as `TRACE_DX` and `TRACE_DY`.

```python
from roman_wfi_grizli import get_trace_offset, measure_gaia_stars
from roman_wfi_grizli.extract_wfi import main as extract

filename = "data/r0104206003001004001_0001_wfi11_grism_cal.asdf"
sky = (267.97186223, 64.81190427)
stars = measure_gaia_stars(filename, catalogue="examples/first_spectrum/gaia_dr3.csv")
dx, dy = get_trace_offset(filename, *sky, registration_stars=stars)
print(f"DX={dx:+.3f}, DY={dy:+.3f} pixels")  # DX=-0.857, DY=+0.196 pixels

# Reuse the measurements directly. The extractor applies the shift once.
extract([filename, "--sky", *map(str, sky), "-o", "registered.fits"],
        registration_stars=stars)
```

Pass the same table to `get_trace` and `find_contaminants` so each source gets its own correction. Omit `--trace-offset` when using a fit. For several exposures, combine the tables with `astropy.table.vstack` and keep the `file` column. All four Python calls accept a saved CSV path as `registration_stars` too.

For a [field fit](#register-a-field-using-other-detectors), use `get_trace_offset(filename, *sky, field_registration=solution)` with the solution or saved ECSV. The target shift includes the shared pointing shift, any fitted rotation and any detector map. For example, the WFI01 prism exposure in the quasar demo has a shared shift of (+0.33, −1.57) pixels and a total shift at the quasar of (−30.06, −11.77) pixels.

### Measure stars from Gaia DR3

```bash
roman-wfi-extract data/r0108801001001011001_0018_wfi04_grism_cal.asdf \
  --sky 264.403222 72.9627402 --gaia --reference-dir references \
  --save-registration-stars outputs/stars.csv -o outputs/registered.fits
```

The extractor sends a sky cone covering each detector to ESA's Gaia archive. It propagates the catalogue positions to the exposure epoch using proper motions, then projects them through the L2 GWCS. For an offline run, replace `--gaia` with `--gaia-catalogue field.csv`. Use a [Gaia DR3 source table](https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html) covering all exposures, with `source_id,ra,dec,pmra,pmdec,ref_epoch,phot_g_mean_mag,ruwe`. Coordinates are in degrees and proper motions in mas/yr. Propagation omits parallax.

For each exposure the code tries up to 48 bright candidates with G < 18, RUWE < 1.4 and measured proper motions. It correlates the L2 pixels with a stellar continuum template and measures both throughput edges for G150 or the blue edge for P127. The template needs the matching ABSFLUX reference even for a count-rate extraction. Use `--calibrate-flux` to calibrate the science spectrum. The fit requires at least five consistent matches and fails explicitly if the field is too sparse. Blended spectra and truncated traces can make the automatic solution unreliable.

Inspect the `REGSTARS` table in each exposure's FITS output or the optional CSV. Both include Gaia source IDs in `star`, propagated coordinates, offsets, edge diagnostics and an `accepted` flag. Reuse the CSV with `--registration-stars outputs/stars.csv` on the same exposures to skip the query and measurement. The Gaia list serves registration. Use a separate source list for [contamination modelling](#find-and-fit-contaminating-sources).

In Python, `measure_gaia_stars(filename)` queries Gaia DR3. For offline use, pass a local Gaia file or Astropy table via `catalogue` as in the [preview example](#preview-the-shift-at-your-target). For P127, supply the matching `absflux` file as well.

### Supply measured offsets

Use `--registration-stars stars.csv` with **observed minus predicted** X and Y offsets relative to the unshifted OPTMODEL.

```bash
roman-wfi-extract data/FILENAME_grism_cal.asdf \
  --sky RA_DEG DEC_DEG --registration-stars stars.csv \
  --reference-dir references --calibrate-flux -o outputs/registered.fits
```

- Supply `x,y,dx,dy` in zero-based L2 detector pixels. For GDPS keep the `optmodel_sha256` column from measurement. Here `x,y` are undispersed positions in this pointing. For several inputs, include `file` or `path` with a unique exposure basename on every row. Optional `accepted`, `star` and `detector` columns filter rejected matches and check identities. The EDF-N `blue_dy` column takes precedence over its coarse `dy`. With only PFAC `dy_blue,dy_red` the mean of the two edges is used.
- At least four distinct stars must span a plane even after omitting one. Prefer six or more surrounding the target. Use independent stars with offsets measured against the same reference version and wavelength convention. Recompute the offsets if these change.
- With `ctx0001` the fit evaluates the detector-to-V2/V3 distortion in the central pixel basis, measures its change in the dispersed position at the OPTMODEL reference wavelength, then fits an affine plane to the remaining offsets. With `gdps` the fit uses just the residual plane. Both methods yield a local translation of the original curved trace. They do not calibrate dispersion as a function of wavelength.
- Inspect `REGRMSX/Y` (leave-one-star-out RMS in pixels), `PLANRMSX/Y` (plane alone), `REGNSTAR`, `REGNEAR` (nearest star in pixels) and `REGEXTR` (outside the stellar convex hull) in each `SPECTRUM`. Set `--max-registration-rms X Y` to reject a run if either RMS exceeds your limit. A small RMS on stars can still hide a local offset. Check independent lines and repeats before interpreting a coadd.

## Register a field using other detectors

The optional field fit works even when the science detector has no usable stars. With GDPS it estimates a common pointing shift from simultaneous stellar spectra after the model's detector correction. The `ctx0001` modes use empirical maps for the 18 SCAs in `roman_0104.pmap` processing. Both methods leave the input ASDF and its WCS unchanged.

Try the [lens demo](lens.py) with saved Gaia measurements on WFI02, WFI07, WFI10 and WFI12. The lens itself is on WFI01 or WFI04. The four science downloads are the same as for the original demo. The bars show the shared pointing shift for each exposure.

```bash
python lens.py --field --output-dir outputs/lens-field
```

In [quasar.ipynb](quasar.ipynb), set `use_field = True` to try the same four anchor detectors. Both extraction modes and the Gaia comparison use the same ICRS centroid for DESI 39633441204994256, **RA 268.57510476°, Dec +64.84913012°**, measured in six Roman direct images.

### Fit a new exposure

Stage one or more `_cal.asdf` files from the **same exposure** as your science file. Use only one file per detector. For example, take the following four from program 1088. The G150 stellar response is bundled.

```python
from pathlib import Path
from roman_wfi_grizli import get_trace, register_field

def detector_file(number):
    return Path(f"data/r0108801001001011001_0018_wfi{number:02d}_grism_cal.asdf")

solution = register_field(
    [detector_file(n) for n in (2, 7, 10, 12)],
    catalogue="gaia_dr3.csv",
)
print(solution.shift, solution.loo_rms, solution.nstars, solution.detectors)
solution.write("0018.ecsv")
x, y, wave = get_trace(detector_file(4), 264.403222, 72.9627402,
                       field_registration=solution)
```

Supply a local [Gaia table](#measure-stars-from-gaia-dr3) covering the anchor detectors, or omit `catalogue` to query Gaia DR3 for each. To reuse measured offsets without Gaia, call `register_field(files, stars="matches.csv")` with the [measured offsets format](#supply-measured-offsets) and a `file` column. A translation needs at least three consistent matches across the supplied files. The optional `rotation=True` fit needs six inliers on at least two detectors. Inspect `solution.stars` for rejected stars and residuals.

Pass the solution or saved ECSV to `get_trace` and `find_contaminants` via `field_registration`. The extractor accepts one ECSV per science exposure, in order. With the demo files, the saved fits also work offline.

```bash
roman-wfi-extract data/r0108801001001011001_0018_wfi04_grism_cal.asdf \
  --sky 264.403222 72.9627402 --field-registration examples/pfac_lens/gdps/field/0018.ecsv \
  --catalogue examples/pfac_lens/components.csv --half-width 14 -o lens_field.fits
```

The code checks the observation ID, disperser and map version on replay. The static map alone requires `ctx0001` and is available for inspection with `field_registration="static"` or `--field-registration static`. Pointing errors of many pixels can remain in that mode. Choose one registration method per run.

Each `SPECTRUM` records the total `TRACE_DX/DY`, method `REGMETH`, map fingerprint `REGMAP` and extrapolation flag `REGEXTR` for the map's training hull. Field solutions also record the anchor detectors `REGSCA`, star count `REGNSTAR`, shared shift `REGSHX/Y`, rotation `REGROT` in radians and leave-one-star-out `REGRMSX/Y`. These RMS values describe the pointing fit. Check the [GDPS validation](calibration/GDPS.md) and [commissioning map tests](calibration/README.md) before interpreting wavelengths.

## Joint extraction of nearby sources

Use one compact group of sources whose dispersed images overlap. For example, a `sources.csv` file can contain a Moffat profile for the lens and Gaussian profiles for its neighbours.

```csv
name,ra,dec,sigma,fwhm,beta
lens,264.403222,72.9627402,,4.0,1.4
A,264.401824,72.9629132,1.65,,
B,264.403385,72.9631271,1.65,,
C,264.404620,72.9625514,1.65,,
D,264.402422,72.9624126,1.65,,
```

```bash
roman-wfi-extract data/FILENAME_grism_cal.asdf \
  --components sources.csv --registration-stars stars.csv \
  --reference-dir references --calibrate-flux -o outputs/group
roman-wfi-quicklook outputs/group/g150_lens.fits -o outputs/lens.png
```

In group mode `-o` is a directory. Each row gives a unique filename-safe name, ICRS degrees and optional widths in pixels. Leave profile columns blank to use `--sigma` or the default one-pixel Gaussian. The example widths are illustrative. Supply measured shapes for science use. Manual `--trace-offset` values shift every source in an exposure together. A fixed `--contamination` image can account for additional sources. Avoid including the same source twice. The single-neighbour template option is separate from group fitting.

The solver uses each native pixel once and solves for all active amplitudes plus one constant sky per dispersion bin. The fitted rectangle spans the traces with `--half-width` + `--background-width` extra pixels on each side. That sum is also the half-width of each saved cutout. A zero background width disables the sky term. Coverage refers to the usable fraction of a component's profile in the fit rectangle. Rejected bins include unidentifiable components, insufficient profile coverage, and variance inflation of 25 or more relative to fitting an isolated profile with known sky.

Each source has its own wavelength grid, flux calibration and output FITS. On valid pixels, `CONTAMINATION` contains the other fitted components plus any supplied fixed model. Subtract it and the fitted `background` from `SCIENCE` to inspect a single source. Rejected pixels have NaN contamination. The fitted rates and their uncertainties already marginalize over sky and neighbours. They condition on the registration, profile shapes and fixed model.

The `*_component_covariance.fits` file contains a `COVARIANCE` array per exposure in (DN/s)². Match `EXTVER` and use the component order in `COMP`. Its first index is the integer detector coordinate along `DISPAXIS` minus `ROW0`, including for decreasing-Y prism spectra. Rejected or absent components have NaN covariance. Do not equate array indices on different components' wavelength grids.

Python users can import `fit_registration`, `Component` and `extract_components` from `roman_wfi_grizli`. The low-level solver accepts a mapping of names to components with already registered traces and returns native rates, component covariance and detector indices. The CLI handles the optional ABSFLUX conversion and FITS writing. Fits are independent by exposure. The software requires a supplied catalogue for discovery and fits no shared multi-roll spectrum.

Run the synthetic tests from the installed project root with `python -m unittest discover -s tests -v`.

## FITS products and calibration

| Extension | Contents |
| --- | --- |
| `SPECTRUM` | Native wavelength centers and edges in Å, trace coordinates, rates and uncertainties in DN/s per dispersion pixel, usable profile fraction, and optional flux density in erg s⁻¹ cm⁻² Å⁻¹. |
| `REGSTARS` | With `--gaia`, `--gaia-catalogue` or a measured table passed from Python, one table of stellar measurements per exposure including rejected candidates. |
| `OVERLAPS` | With `--catalogue`, one table per exposure with source IDs, orders, detector rows, separations and wavelength ranges. The matching `SPECTRUM` records `NNEIGH` and `order_mask`. |
| `SCIENCE`, `ERROR`, `CONTAMINATION`, `VALID`, `PROFILE` | Rectified cutouts in increasing wavelength order. The science cutout contains the input samples before background or contamination subtraction. |
| `DETECTOR_X`, `DETECTOR_Y` | Original detector pixel coordinates for the cutout samples. |
| `COMBINED` | Inverse-variance wavelength-space combination for multiple exposures. In rate mode the density is DN/s/Å. Adjacent rebinned bins can be correlated. |

Use `EXTVER` to match a per-exposure `SPECTRUM` table with its 2D cutouts. The default single-target fit uses a pixel-integrated Gaussian profile and a local background. `OFFDET` flags a direct position outside the detector. Fluxes from the commissioning ABSFLUX files are provisional. Spectroscopic flat-fielding, field-wide trace modeling, and precision wavelength calibration require additional work.
