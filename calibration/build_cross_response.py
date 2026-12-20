"""Rebuild the wavelength and field dependent cross-order response from G150 L2 images.

The manifest fixes the stellar sample, epoch-corrected GDPS anchors and
catalogue fluxes. No validation frames or previous templates enter this build.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import warnings

from astropy.table import Table
import numpy as np
from scipy import ndimage as ndi, sparse

from roman_wfi_grizli.cross_orders import _blocks
from roman_wfi_grizli.cross_order_response import features, modes, ramp
from roman_wfi_grizli.cross_order_sed import WAVE, continuum
from roman_wfi_grizli.products import open_exposure


# One folded wing. Pixel centres are expressed in the GDPS order frame.
U, V = np.meshgrid(np.arange(0., 924., 4.), np.arange(-260., 2584., 4.))
MANIFEST = Path(__file__).with_name("cross_response_training.csv")


def measure(task):
    path, rows = task
    with open_exposure(path) as exp:
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        image = _blocks(exp.science, valid)
    bg = image[::3, ::3]
    noise = 1.05*np.nanmedian(abs(np.diff(image[::2, ::2], axis=0)))
    sky = np.percentile(bg[np.isfinite(bg)], 25)+.85*noise
    stamps = []
    for row in rows:
        # Inverse of _Frame.coordinates, including reflection.
        x0, y0 = row["x0"], row["y0"]
        h, k = (row["x1"]-x0)/1350., (row["y1"]-y0)/1350.
        u = row["side"]*U
        along = V+.65*h*u
        yy = (y0+k*along-1.5)/4.
        xx = (x0+u*(1.+.55*(k-1.))+h*along-1.5)/4.
        y = max(0, int(yy.min())-4)
        x = max(0, int(xx.min())-6)
        crop = image[y:int(yy.max())+5, x:int(xx.max())+6]
        filtered = ndi.median_filter(np.nan_to_num(crop, nan=sky), size=(1, 5))
        filtered[~np.isfinite(crop)] = np.nan
        stamps.append(ndi.map_coordinates(filtered, [yy-y, xx-x], order=1, cval=np.nan)-sky)
    return stamps, noise


def field(stars):
    return features(stars["fx"].data*stars["side"].data/.4, stars["fy"].data/.22).T


def initial_scale(stars, v):
    """Approximate Jy normalization for alignment, before the spectral inversion."""
    j = 1594.*10**(-.4*stars["j_m"].data)
    h = 1024.*10**(-.4*stars["h_m"].data)
    w = ramp(v, 450., 870.)
    return h[:, None, None]*(1.-w)+j[:, None, None]*w


def alignment(stars, stamps):
    """Alternate a robust mean profile and a global smooth field distortion.

    The first five modes in each direction describe the bow. Six describe
    the upper fan. Include a weak prior against large distortions.
    """
    design = field(stars)
    warp = np.zeros((5, 2, 11), np.float32)
    # Approximate leading-edge shear from the training set, in pixels.
    warp[0, 0, 0] = 26.
    warp[0, 1, :2] = [20., 27.]
    warp[0, 0, 5] = 3.
    warp[0, 1, 5:7] = [-2., -3.]
    warp[2, 0, :2] = [15., 18.]
    warp[2, 0, 5:7] = [10., 12.]
    warp[1, 1, 2] = -6.
    warp[1, 1, 7] = 6.
    schedule = [(4, 4), (3, 4), (3, 3), (3, 3), (2, 2), (2, 2), (2, 2),
                (2, 1.5), (2, 1.25), (2, 1.)]
    for it, (stride, smooth) in enumerate(schedule):
        sample = np.s_[it % stride::stride, (it+1) % stride::stride]
        u, v = U[sample], V[sample]
        mask = (u > 75.) & (u < 690.) & (v > -166.) & (v < 2040.)
        spatial = modes(u, v).reshape(11, -1)
        coefficients = (design@warp.reshape(5, -1)).reshape(len(stars), 2, -1)
        obs = np.empty((len(stars), *u.shape), np.float32)
        scale = initial_scale(stars, v)
        unc = (stars["noise"].data[:, None, None]/scale).astype(np.float32)
        for n, stamp in enumerate(stamps):
            du, dv = (coefficients[n]@spatial).reshape(2, *u.shape)
            coords = [(v+260.+dv)/4., (u+du)/4.]
            obs[n] = ndi.map_coordinates(stamp, coords, order=1, cval=np.nan)/scale[n]
        mean = np.nan_to_num(np.nanmedian(obs, axis=0))
        wt = 1./(.045**2+unc**2+(.18*mean)**2+(.65*(obs-mean))**2)
        mean = np.nansum(obs*wt, axis=0)/np.maximum(np.nansum(wt, axis=0), .01)
        mean = ndi.gaussian_filter(mean, smooth/stride)
        my, mx = np.gradient(mean, 4*stride)
        jac = np.concatenate([spatial*mx.ravel(), spatial*my.ravel()])[:, mask.ravel()]
        residual = obs[:, mask]-mean[mask]
        wt = 1./((unc[:, mask]+.025+.145*mean[mask])**2+(residual*.68)**2)
        lhs, rhs = np.zeros((110, 110)), np.zeros(110)
        for n, f in enumerate(design):
            weighted = jac*np.nan_to_num(wt[n])
            lhs += np.kron(np.outer(f, f), weighted@jac.T)
            rhs -= np.kron(f, weighted@np.nan_to_num(residual[n]))
        prior = np.tile([8, 12, 8, 7, 5, 8, 12, 8, 7, 5, 5], 10)
        penalty = 3/stride**2/np.square(prior)*100.
        delta = np.linalg.solve(lhs+np.diag(penalty), rhs-warp.ravel()*penalty)
        warp += np.clip(delta.reshape(warp.shape), -8., 8.)*.85
        print(f"Alignment iteration {it+1}   largest step {abs(delta).max():.3f} pixels", flush=True)
    return warp


def align(stars, stamps, warp):
    spatial = modes(U, V).reshape(11, -1)
    weights = (field(stars)@warp.reshape(5, -1)).reshape(len(stars), 2, -1)
    for n, stamp in enumerate(stamps):
        du, dv = (weights[n]@spatial).reshape(2, *U.shape)
        stamps[n] = ndi.map_coordinates(stamp, [(V+260.+dv)/4., (U+du)/4.], order=1, cval=np.nan)


def stack(stars, stamps):
    """Reference broadband image in DN/s for a fiducial star with H flux of 1 Jy."""
    j = 1594.*10**(-.4*stars["j_m"].data)
    h = 1024.*10**(-.4*stars["h_m"].data)
    p = ramp(V, 430., 900.)
    out = np.zeros_like(U)
    for i in range(0, len(V), 24):
        sl = np.s_[i:i+24]
        norm = h[:, None, None]*(1.-p[sl])+j[:, None, None]*p[sl]/1.24
        x = stamps[:, sl]/norm
        unc = stars["noise"].data[:, None, None]/norm
        mean = np.nanmedian(x, axis=0)
        for _ in range(3):
            wt = 1./((.013+unc+.08*mean)**2+(.80*(x-mean))**2)
            mean = np.nansum(x*wt, axis=0)/np.maximum(np.nansum(wt, axis=0), .01)
        out[sl] = mean
    return out


def spectral_basis(mean):
    """Infer two effective defocused spots at 1.5 µm from a broadband stack.

    Use a thin-grating blaze prior on both surfaces. Each family combines
    the two permutations of its orders. Displacements from the refracted
    zero order scale with wavelength. This approximation cannot separate
    the individual surface efficiencies or uniquely recover the PSFs.
    """
    u, v = U[::3, ::3], V[::3, ::3]
    signal = mean[::3, ::3].clip(0., 3.)
    wave = np.linspace(1., 1.91, 71)
    scale = wave/1.5
    basis = np.array([np.interp(wave, WAVE, row) for row in np.eye(len(WAVE))])
    efficiency = np.sinc(1.31/wave[None, :]-np.arange(3)[:, None])**2
    # Fnu / lambda photon weighting and inverse Jacobian of the footprint.
    throughput = 2*efficiency[[0, 2]]*efficiency[1]/(scale**2*wave)
    throughput[:, [0, -1]] *= .5
    ref = continuum(10., .79, 9., 8.75, 8.68)[0]
    ref /= ref[4]

    # Sparse bilinear sampling operator. The 56-pixel offset approximates
    # the chromatic shift of GDPS order zero about the 1.5 µm anchor.
    rows, cols, values, wavelengths = [], [], [], []
    for j, ratio in enumerate(scale):
        x = (u/ratio/12.).ravel()
        y = (((v+56.)/ratio-56.+260.)/12.).ravel()
        for dx in (0, 1):
            for dy in (0, 1):
                ix, iy = x.astype(int)+dx, np.floor(y).astype(int)+dy
                ok = (ix >= 0) & (ix < u.shape[1]) & (iy >= 0) & (iy < u.shape[0])
                rows.append(np.flatnonzero(ok))
                cols.append(iy[ok]*u.shape[1]+ix[ok])
                values.append(((1.-abs(x-ix))*(1.-abs(y-iy)))[ok, None]*throughput[:, j])
                wavelengths.append(np.full(ok.sum(), j, dtype=np.int16))
    rows, cols, values, wavelengths = map(np.concatenate, (rows, cols, values, wavelengths))

    def operator(weights):
        return sparse.hstack([
            sparse.csr_matrix((values[:, k]*weights[wavelengths], (rows, cols)),
                              shape=(u.size, u.size)) for k in range(2)], format="csr")

    # Regularized Richardson-Lucy updates with finite support. Exclude the
    # parent core. The sharp broadband profile is calibrated separately.
    centers = np.array([675., 2025.])[:, None, None]
    distance = np.hypot(u[None, :, :], v[None, :, :]-centers)
    psf = np.exp(-.5*(distance/560.)**4)
    op = operator(ref@basis)
    valid = (u > 78).ravel().astype(float)
    norm = op.T@valid
    for _ in range(20):
        prediction = (op@psf.ravel()).clip(.002)
        correction = op.T@(valid*signal.ravel()/prediction)
        psf = (psf.ravel()*np.where(norm > .08, correction/norm.clip(.08), 1.)).reshape(psf.shape)
        psf = ndi.gaussian_filter(psf, (0, .42, .42))*(distance < 1060.)
    # Collapse the 71 monochromatic evaluations into six Fnu weights.
    rates = np.array([(operator(row)@psf.ravel()).reshape(u.shape) for row in basis])
    rates = np.array([ndi.map_coordinates(r, np.indices(U.shape)/3., order=1, mode="nearest")
                      for r in rates])
    rates = np.maximum(rates, 0.)+.00003
    return rates / np.tensordot(ref, rates, axes=1)


def calibrate(stars, stamps, basis):
    """Fit the spatial amplitude and low-order field and colour corrections."""
    flux = np.array([continuum(s["g"], s["bp_rp"], s["j_m"], s["h_m"], s["k_m"])[0]
                     for s in stars])
    colour = np.clip(np.log(flux[:, 2]/flux[:, 4])-.2, -.34, .34)*3.
    design = np.column_stack([np.ones(len(stars)), field(stars), colour]).astype(np.float32)
    products = (design[:, :, None]*design[:, None, :]).reshape(len(design), -1)
    penalty = np.diag([.01, 4., 4., 8., 8., 8., 12.])
    mean = np.zeros(U.shape, np.float32)
    corr = np.zeros((7, *U.shape), np.float32)
    # Combine corresponding pixels robustly, allowing each training
    # measurement its own noise after division by the spectral response.
    for i in range(0, len(V), 24):
        sl = np.s_[i:i+24]
        response = basis[:, sl].reshape(len(WAVE), -1).astype(np.float32)
        scale = flux.astype(np.float32)@response
        y = stamps[:, sl].reshape(len(stars), -1)/scale
        unc = stars["noise"].data[:, None].astype(np.float32)/scale
        valid = np.isfinite(y)
        avg = np.nan_to_num(np.nanmedian(y, axis=0)).clip(0., 4.)
        for _ in range(3):
            weight = 1./((.018+unc+.10*avg)**2+(.71*(y-avg))**2)
            avg = np.nansum(y*weight, axis=0)/np.maximum(np.nansum(weight, axis=0), .01)
        shape = mean[sl].shape
        mean[sl] = avg.reshape(shape)
        prediction = avg[None, :]
        for _ in range(2):
            sig = avg+.02
            wt = valid*(.16*sig)**2/((.008+unc+.12*avg)**2+(.65*(np.nan_to_num(y)-prediction))**2)
            rhs = (design.T@(wt*np.nan_to_num((y-avg)/sig))).T
            lhs = (products.T@wt).T.reshape(-1, 7, 7)
            coef = np.linalg.solve(lhs+penalty, rhs[..., None])[..., 0]
            prediction = avg+sig*(design@coef.T)
        corr[:, sl] = coef.T.reshape(7, *shape)

    # Smooth, taper the boundary, and keep the ordinary trace out.
    mean = ndi.gaussian_filter(ndi.median_filter(mean, (1, 3)), (.59, .48))
    mean = np.clip(mean-.015, 0., 4.)
    mean *= ramp(mean, .012, .05)*ramp(U, 901., 784.)*ramp(V, -230., -125.)*ramp(V, 2510., 2180.)
    mean *= ramp(V-np.maximum(U-175, 0)*.62, -185., -150.)
    mean[:, :18] = mean[:, 18:19]
    corr = ndi.gaussian_filter(corr, (0, 3.8, 3.8))
    return mean, corr[:, ::3, ::3].clip(-.45, .45)


def build(root, output, workers):
    stars = Table.read(MANIFEST)
    groups = groupby(stars, key=lambda row: row["file"])
    tasks = [(root/str(int(name[1:6]))/"L2"/name, list(rows)) for name, rows in groups]
    # Pass only the required numbers to each worker.
    inputs = [(path, [dict(row) for row in rows]) for path, rows in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(measure, inputs))
    stamps = np.stack([stamp for group, _ in results for stamp in group])
    stars["noise"] = np.asarray([sig for group, sig in results for _ in group], dtype=np.float32)
    del results
    print(f"Measured {len(stars)} wings in {len(inputs)} frames", flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        warp = alignment(stars, stamps)
        align(stars, stamps, warp)
        basis = spectral_basis(stack(stars, stamps))
        mean, corr = calibrate(stars, stamps, basis)
    np.savez_compressed(output, mean=np.round(mean*12000).astype("u2"),
                        response=np.round(basis[:, ::3, ::3]*12000).astype("u2"),
                        corr=np.round(corr*4000).astype("i2"), warp=warp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing 1042/L2 and 1088/L2")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.root, args.output, args.workers)
