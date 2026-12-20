"""Rebuild the empirical G150 wing from the six program 1088 L2 exposures."""
import argparse
from pathlib import Path
import warnings

from astropy.table import Table
import numpy as np
from scipy import ndimage as ndi

from roman_wfi_grizli.cross_orders import _BLOCK, _blocks, _grid, _project, _ramp
from roman_wfi_grizli.products import open_exposure


def wings(exposure, ra, dec, u, v):
    frame = _project(exposure, ra, dec)
    if frame is None:
        raise ValueError(f"No GDPS prediction for {exposure.path.name}")
    valid = (exposure.dq == 0) & np.isfinite(exposure.science) & (exposure.error > 0)
    grid = _blocks(exposure.science, valid)
    region = frame.region(grid.shape)
    image = grid[region]
    x, y = _grid(region, frame)
    # Estimate the pedestal from the outer part of this stamp.
    control = (abs(x) > 835) | (y < -160) | (y > 2200)
    noise = 1.05*np.nanmedian(abs(np.diff(image, axis=0)))
    sky = np.nanpercentile(image[control], 25) + .85*noise
    diff = ndi.median_filter(np.nan_to_num(image-sky), size=(1, 7))
    diff[~np.isfinite(image)] = np.nan
    # Invert the affine grid and fold both wings onto a common half-plane.
    jac = np.array([[a[1, 0]-a[0, 0], a[0, 1]-a[0, 0]] for a in (y, x)])
    stack = []
    for side in (-1, 1):
        coords = np.linalg.solve(jac, [v.ravel()-y[0, 0], side*u.ravel()-x[0, 0]])
        stack.append(ndi.map_coordinates(diff, coords, order=1, cval=np.nan).reshape(u.shape))
    stack = np.stack(stack)
    # Independently normalize the two components before combining stars.
    low = np.nanmedian(stack[:, (u>140) & (u<370) & (v>140) & (v<490)])
    high = np.nanmedian(stack[:, (u>130) & (u<320) & (v>960) & (v<1610)])
    if not np.all(np.isfinite([low, high])) or min(low, high) < 2*noise:
        raise ValueError(f"Unusable template star in {exposure.path.name}")
    weight = _ramp(v, 450, 860)
    return stack/((1.-weight)*low + weight*high)


def build(directory):
    stars = Table.read(Path(__file__).with_name("cross_order_stars.csv"))
    u, v = np.meshgrid(np.arange(0., 904., _BLOCK), np.arange(-240., 2324., _BLOCK))
    stack = []
    for row in stars:
        with open_exposure(directory/row["file"]) as exposure:
            stack.extend(wings(exposure, row["ra"], row["dec"], u, v))
            print(exposure.path.name, flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        wing = np.nanmedian(stack, axis=0)
    wing = ndi.gaussian_filter(ndi.median_filter(np.nan_to_num(wing), size=3), .85)
    # The model has no parent spectrum. Taper toward the finite support of
    # the observed wings and suppress residual sky fluctuations.
    wing = np.minimum(wing, 5.)
    wing[:, :13] = wing[:, 13:14]
    wing *= _ramp(u, 840, 745)*_ramp(v, 2220, 1910)*_ramp(v, -200, -118)
    wing *= _ramp(v-.62*np.maximum(u-170, 0), -185, -150)
    return np.maximum(wing-.035, 0.)*_ramp(wing, .05, .15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with the program 1088 L2 ASDFs")
    parser.add_argument("output", type=Path, help="output template .npz")
    args = parser.parse_args()
    np.savez_compressed(args.output, wing=build(args.directory).astype(np.float32))
