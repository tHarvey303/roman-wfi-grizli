# Roman WFI spectra with Grizli

Extract a 1D spectrum and its 2D trace at a known position in Roman WFI grism (G150) or prism (P127) Level 2 rate images. Combine exposures of the same disperser, including different roll angles, and inspect both dispersers in one quicklook.

## Workshop notebook

Start with [Extract a Roman quasar](quasar.ipynb). The notebook downloads four public Roman exposures and the matching commissioning reference files, extracts both spectra, and plots the Hβ and [O III] region. The four exposures take about 850 MB of disk space. The notebook caches downloads and provides an optional Roman direct-image cutout.

## Install

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab quasar.ipynb
```

For the command-line tools alone, use `python -m pip install .`. Grizli is built from source by pip. A C compiler may be needed on your platform. The extraction uses Grizli's optimal weighting with Roman's own trace and wavelength model. [Grizli installation](https://grizli.readthedocs.io/en/stable/grizli/install.html)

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

## FITS products and calibration

| Extension | Contents |
| --- | --- |
| `SPECTRUM` | Native wavelength centers and edges in Å, trace coordinates, rates and uncertainties in DN/s per dispersion pixel, usable profile fraction, and optional flux density in erg s⁻¹ cm⁻² Å⁻¹. |
| `SCIENCE`, `ERROR`, `CONTAMINATION`, `VALID`, `PROFILE` | Rectified cutouts in increasing wavelength order. The science cutout contains the input samples before background or contamination subtraction. |
| `DETECTOR_X`, `DETECTOR_Y` | Original detector pixel coordinates for the cutout samples. |
| `COMBINED` | Inverse-variance wavelength-space combination for multiple exposures. In rate mode the density is DN/s/Å. Adjacent rebinned bins can be correlated. |

Use `EXTVER` to match a per-exposure `SPECTRUM` table with its 2D cutouts. The extractor fits a pixel-integrated Gaussian profile and a local background. It assumes a compact source with an undispersed position on the selected detector. Fluxes from the commissioning ABSFLUX files are provisional. Spectroscopic flat-fielding, field-wide trace modeling, and precision wavelength calibration require additional work.
