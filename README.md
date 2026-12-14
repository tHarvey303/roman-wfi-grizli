# Roman WFI spectra with Grizli

Extract a 1D spectrum and its 2D trace at a known position in Roman WFI grism (G150) or prism (P127) Level 2 rate images. Combine exposures of the same disperser, including different roll angles, and inspect both dispersers in one quicklook.

## Workshop demos

1. [Extract a Roman quasar](quasar.ipynb) combines grism and prism observations and plots Hβ and [O III]. The notebook caches four public exposures (about 850 MB) and offers an optional direct-image cutout.
2. [Separate the PFAC lens and four lensed images](lens.ipynb) uses stars to register the traces and fits five overlapping spectra. Run the same demo as a [Python script](lens.py) or [preview the result](examples/pfac_lens/preview.png).

## Install

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab quasar.ipynb
```

For the command-line tools alone, use `python -m pip install .`. Grizli is built from source by pip. A C compiler may be needed on your platform. The extraction uses Grizli's optimal weighting with Roman's own trace and wavelength model. [Grizli installation](https://grizli.readthedocs.io/en/stable/grizli/install.html)

## Predict a trace from sky coordinates

`get_trace` reads the Level 2 WCS and selects the bundled G150 or P127 CRDS optical model (`ctx0001`). It works offline with just the calibrated ASDF file.

```python
from roman_wfi_grizli import get_trace

filename = "data/r0108801001001011001_0018_wfi04_grism_cal.asdf"
xpix, ypix, wave = get_trace(filename, 264.403222, 72.9627402)
```

Give RA and Dec in ICRS degrees. The three arrays contain zero-based detector X, Y and wavelength in Å for the first order. Pass `wavelength=[15207.0]` to evaluate a specific wavelength. The undispersed position must be on the detector. The returned trace can extend beyond its edges.

The bundled models have ground calibration. To apply [stellar registration](#stellar-registration), pass `registration_stars="examples/pfac_lens/stars.csv"` for this exposure or supply your own matching CSV for another exposure.

## PFAC lens demo

From the installed checkout, run the script or open `jupyter lab lens.ipynb` for a walkthrough.

```bash
python lens.py
```

The script downloads four G150 exposures from program 1088 (about 855 MB) into `data/` and caches the two CRDS references in `references/`. To use existing files, pass `--offline --data-dir PATH_TO_L2 --reference-dir PATH_TO_REFERENCES`. The output directory defaults to `outputs/lens/`. Use `--output-dir` to keep another run or `--overwrite` to replace the demo products.

- **Stellar registration** uses [44 stellar matches](examples/pfac_lens/stars.csv) across four dithers. The 2MASS stars have Gaia DR3 positions propagated to the observing epoch. Their offsets were measured against `roman_wfi_grism_optmodel_ctx0001.yaml` on RomanCal 1.2.0 data with context `roman_0104.pmap`. The bars compare the two-dimensional leave-one-star-out RMS with and without GWCS distortion. Expect extrapolation warnings in all four exposures because the lens lies outside the stellar convex hull.
- **Joint extraction** fits the [lens and images A–D](examples/pfac_lens/components.csv) plus sky on each detector row. Inspect `lens.png`, the five `g150_*.fits` spectra and `g150_component_covariance.fits`. In the figure, follow image B's [O III] λ5007 from 1.5207 µm on B's wavelength scale to about 1.5070 µm on the lens scale. The lens and B share pixels there, so use caution interpreting any apparent foreground line. An unmodelled trace remains near −18 pixels.

## Get the data

1. **Find exposures.** Search the [MAST Roman WFI portal](https://mast.stsci.edu/search/ui/) by sky position or program. Select Level 2 products ending in `_grism_cal.asdf` or `_prism_cal.asdf` for the individual detectors that cover your target. The `_wcs.asdf` sidecars can help check coverage. For scripted discovery, MAST documents Roman queries with `astroquery.mast.MastMissions`. [Roman Archive Quick Start](https://outerspace.stsci.edu/spaces/Roman/pages/473858394/Quick+Start+Guide)
2. **Stage the selected files.** Use the MAST download links or anonymously copy the product keys from the public S3 archive. Any equivalent local copy of a supported Level 2 file works. [Roman cloud access](https://roman-docs.stsci.edu/data-handbook/accessing-wfi-data/the-roman-archive-in-mast/cloud-access)
3. **Get the spectroscopic references.** Use the Roman CRDS OPTMODEL for the disperser, which includes detector geometry. ABSFLUX is optional and gives a preliminary flux scale. The download helper retrieves the named commissioning releases. Pass `--optmodel` and `--absflux` to select other compatible reference files. [Roman spectroscopic reference products](https://roman-docs.ipac.caltech.edu/data-handbook/roman-wfi-data-pipelines/roman-wide-field-spectroscopy-pipelines/calibration-data-pipeline)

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

- **Trace registration.** `--trace-offset` adds `DX DY` to the dispersed trace in detector pixels. You can omit it for an initial check. The commissioning models can predict traces many pixels from their measured locations. Check the 2D trace and estimate offsets from nearby stellar traces or an independent wavelength reference before interpreting a spectrum. The workshop notebook supplies offsets measured for its specific exposures. Use `--xy X Y` for a known zero-based **undispersed** detector position, once per exposure.
- **Contamination.** `--contamination` subtracts a detector-aligned rate model in DN/s. `--neighbor-profile` instead fits a single neighboring trace jointly when given its detector-aligned profile fractions. Supply one FITS model or profile per exposure. The aperture and sidebands must cover enough of the neighbor to constrain it. Direct imaging is optional and can help identify neighbors.
- **Quicklook.** The 1D and 2D panels share a wavelength axis. Use `--image F146 path/to/mosaic.asdf` or a celestial WCS FITS image for a cutout, `--feature` to select a zoom center in µm, and `--redshift` to mark candidate lines at a known redshift. The compass gives the blue-to-red dispersion direction in degrees east of north.

Run either command with `--help` for aperture, masking, and display options.

## Stellar registration

Use `--registration-stars stars.csv` with `--sky`, `--xy` or `--components` to fit a position-dependent correction separately in each exposure. Supply measured **observed minus predicted** X and Y offsets of reliable stars relative to the unshifted OPTMODEL. This option takes the place of `--trace-offset`. The extractor uses measured matches you provide. It does not detect or identify stars.

```bash
roman-wfi-extract data/FILENAME_grism_cal.asdf \
  --sky RA_DEG DEC_DEG --registration-stars stars.csv \
  --reference-dir references --calibrate-flux -o outputs/registered.fits
```

- The required columns are `x,y,dx,dy` in zero-based L2 detector pixels. Here `x,y` are undispersed positions in this pointing. For several inputs, include `file` or `path` with a unique exposure basename on every row. Optional `accepted`, `star` and `detector` columns filter rejected matches and check identities. The EDF-N `blue_dy` column takes precedence over its coarse `dy`. With only PFAC `dy_blue,dy_red` the mean of the two edges is used.
- At least four distinct stars must span a plane even after omitting one. Prefer six or more surrounding the target. Use independent stars with offsets measured against the same reference version and wavelength convention. Recompute the offsets if these change.
- The fit evaluates the detector-to-V2/V3 distortion in the central pixel basis, measures its change in the dispersed position at the OPTMODEL reference wavelength, then fits an affine plane to the remaining offsets. This yields a local translation of the original curved trace. It does not calibrate dispersion as a function of wavelength.
- Inspect `REGRMSX/Y` (leave-one-star-out RMS in pixels), `PLANRMSX/Y` (plane alone), `REGNSTAR`, `REGNEAR` (nearest star in pixels) and `REGEXTR` (outside the stellar convex hull) in each `SPECTRUM`. Set `--max-registration-rms X Y` to reject a run if either RMS exceeds your limit. A small RMS on stars can still hide a local offset. Check independent lines and repeats before interpreting a coadd.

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

Python users can import `fit_registration`, `Component` and `extract_components` from `roman_wfi_grizli`. The low-level solver accepts a mapping of names to components with already registered traces and returns native rates, component covariance and detector indices. The CLI handles the optional ABSFLUX conversion and FITS writing. Fits are independent by exposure. The software does not infer a catalogue, fit a shared multi-roll spectrum or model higher orders automatically.

Run the synthetic tests from the installed project root with `python -m unittest discover -s tests -v`.

## FITS products and calibration

| Extension | Contents |
| --- | --- |
| `SPECTRUM` | Native wavelength centers and edges in Å, trace coordinates, rates and uncertainties in DN/s per dispersion pixel, usable profile fraction, and optional flux density in erg s⁻¹ cm⁻² Å⁻¹. |
| `SCIENCE`, `ERROR`, `CONTAMINATION`, `VALID`, `PROFILE` | Rectified cutouts in increasing wavelength order. The science cutout contains the input samples before background or contamination subtraction. |
| `DETECTOR_X`, `DETECTOR_Y` | Original detector pixel coordinates for the cutout samples. |
| `COMBINED` | Inverse-variance wavelength-space combination for multiple exposures. In rate mode the density is DN/s/Å. Adjacent rebinned bins can be correlated. |

Use `EXTVER` to match a per-exposure `SPECTRUM` table with its 2D cutouts. The default single-target fit uses a pixel-integrated Gaussian profile and a local background. The CLI expects undispersed positions on the selected detector. Fluxes from the commissioning ABSFLUX files are provisional. Spectroscopic flat-fielding, field-wide trace modeling, and precision wavelength calibration require additional work.
