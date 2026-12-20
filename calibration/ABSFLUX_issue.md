# Possible normalization discrepancy in in-flight G150 ABSFLUX calibration (20261214) — fluxes ~12× higher than direct imaging

Hi all,

I've been implementing the new in-flight optical model and absolute flux calibration in [roman-wfi-grizli](https://github.com/tHarvey303/roman-wfi-grizli), and I noticed a significant discrepancy in the normalization of the new G150 ABSFLUX reference file.

The new optical model itself appears to work very well, with substantially improved trace predictions compared with the commissioning model.

### Reference files

- `roman_wfi_grism_absflux_20261214.asdf` (in-flight)
- `roman_wfi_grism_absflux_0001.asdf` (previous CRDS reference)

### Calibration method

Following the absolute flux demonstration notebook, I extract a background-subtracted 1D spectrum from Roman L2 data in DN/s, convert it to a rate density using the local wavelength bin width, and divide by the interpolated sensitivity.

```python
# wavelength and bin widths in nm
sensitivity = np.interp(wavelength_nm, ref_wavelength, ref_sensitivity)

# Output in W/m²/nm
flux = (rate_dn_s / bin_width_nm) / sensitivity

# Convert to erg/s/cm²/Å
flux_cgs = flux * 100
```

The reference file specifies `unit_flux = "m2 DN nm / (W s)"` and `unit_wl = "nm"`.

### Comparison with direct imaging

I compared independently extracted G150 spectra of 180 Gaia stars across 14 detectors in the PFAC field (program 1088) against Roman F158 direct imaging (program 1084).

For this check, I used simple 11-pixel-wide aperture extractions with local background subtraction, independent of Grizli's optimal extraction weights.

| ABSFLUX reference | Median G150 / F158 flux density | 16th–84th percentile |
|---|---:|---:|
| CRDS 0001 | 0.78 | 0.72–0.84 |
| In-flight 20261214 | 12.22 | 11.38–13.21 |

The discrepancy appears systematic across the detectors.

![Flux calibration comparison](https://raw.githubusercontent.com/tHarvey303/roman-wfi-grizli/main/calibration/gdps_flux.png)

### Independent grism / prism comparison

I also extracted the same quasar (DESI 39633441204994256, z = 2.0718) from G150 and P127 commissioning observations in program 1042.

| Measurement | Flux density (µJy) |
|---|---:|
| G150 with CRDS 0001 | 41.5 |
| G150 with in-flight 20261214 | 633.1 |
| P127 with CRDS 0001 | 39.1 |
| F146 direct imaging | 54.7 |
| F184 direct imaging | 58.9 |

The spectroscopic measurements are median flux densities over 1.30–1.65 µm. Both G150 measurements use identical detector pixels, extraction weights, trace positions and wavelength solutions.

Across all 18 detectors, the new response produces a median factor of 15.67 higher flux density than the previous reference at fixed count rate.

I appreciate that the imaging and spectroscopic comparisons have different bandpasses and aperture corrections, but these differences seem unlikely to explain an order-of-magnitude discrepancy.

### Questions

- Is the expected input to the new sensitivity function in DN/s per pixel, DN/s/nm, DN/s/Å, or another normalization?
- Is there an additional gain, dispersion, or flux normalization factor applied internally by the GDPS pipeline?
- Could there be a factor-of-ten unit conversion discrepancy in the new sensitivity curves or their documented units?
- Would it be possible to provide a worked numerical example using one of the CALSPEC standards used to derive the calibration?

The observations used here were processed with RomanCal 1.2.0 and CRDS context `roman_0104.pmap`.

The validation code and further details are available here:

- [Flux comparison code](https://github.com/tHarvey303/roman-wfi-grizli/blob/main/calibration/check_gdps_flux.py)
- [Validation results](https://github.com/tHarvey303/roman-wfi-grizli/blob/main/calibration/GDPS.md#flux-and-provenance)

Thanks!
