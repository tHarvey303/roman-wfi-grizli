"""Photometric prediction and fitting of bright-star cross orders in Roman G150 images.

The two bows and the diffuse halo use nearby GDPS orders as anchors. No
individual diffraction pair is identified or assigned a throughput here.
"""
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import numpy as np
from scipy import ndimage as ndi

from . import cross_order_bright as bright, cross_order_fronts as fronts, cross_order_halo as halo
from . import cross_order_inner as inner
from . import cross_order_stack as stack
from .cross_order_background import estimate as estimate_background
from . import cross_order_response as response, gdps
from .cross_order_response import ramp as _ramp
from .cross_order_sed import WAVE, continuum
from .gaia import _candidates
from .products import open_exposure
from .roman_trace import _bundled_model


_BLOCK = 4
_TEMPLATE = "g150_cross_orders_v1.npz"
_SEPARATION = 1350.  # pixels between the reference orders on the template grid


@dataclass(frozen=True)
class _Frame:
    """Zero-based detector positions of the 1.50 µm order anchors."""

    x0: float
    y0: float
    x1: float
    y1: float

    def coordinates(self, x, y):
        # Remove the local trace tilt and normalize the order spacing. The
        # two small empirical terms approximate the transverse stretch and
        # tilt of the wings over the focal plane before fitting the residual.
        h = (self.x1-self.x0)/_SEPARATION
        k = (self.y1-self.y0)/_SEPARATION
        along = (y-self.y0)/k
        u = (x-self.x0-h*along)/(1.+.55*(k-1.))
        return u, along-.65*h*u

    def region(self, shape):
        ny, nx = shape
        x, y = int(self.x0), int(self.y0)
        return (slice(max(0, (y-460)//_BLOCK), min(ny, (y+2750)//_BLOCK)),
                slice(max(0, (x-1170)//_BLOCK), min(nx, (x+1170)//_BLOCK)))


def _reference(exp, ra, dec):
    """Find a valid source SCA without extrapolating the chip distortion."""
    model = _bundled_model("G150")
    fx, fy = gdps.field_angles(exp, ra, dec)
    if not np.isfinite([fx, fy]).all():
        return None
    detector = exp.detector
    xy = model.field_to_sca(detector, fx, fy)
    if not model.distortion.valid(*xy):
        # Trace from the closest available SCA onto this detector. Never
        # extend a chip polynomial beyond its calibrated margin.
        focal = np.array([fx, fy])*3600.
        detector = min(model._sca_centers, key=lambda sca:
                       np.linalg.norm(model.field_pixels(sca, focal) - model._center))
        xy = model.field_to_sca(detector, fx, fy)
        if not model.distortion.valid(*xy):
            return None
    return model, detector, xy, fx


def _project(exp, ra, dec):
    """Use a valid reference SCA even when only the lower bow hits this SCA."""
    ref = _reference(exp, ra, dec)
    if ref is None:
        return None
    model, detector, xy, fx = ref
    zero = model.trace(detector, *xy, order=0, wavelength=[15000.], output_detector=exp.detector)
    first = model.trace(detector, *xy, wavelength=[10000., 15000., 19000.], output_detector=exp.detector)
    x0, y0 = zero.x[0], zero.y[0]
    x1, y1 = first.x[1], first.y[1]
    if not np.isfinite([x0, y0]).all():
        # Only the upper component can be on the detector. Infer the frame
        # from the first-order direction if order zero is out of domain.
        if not np.isfinite([first.x, first.y]).all():
            return None
        x0 = x1 - 1.6*(first.x[2]-first.x[0])
        y0 = y1 - 1.6*(first.y[2]-first.y[0])
    elif not np.isfinite([x1, y1]).all():
        # Only the lower component is observable. A nominal spacing is
        # sufficient to seed the local fit around the measured zero order.
        x1, y1 = x0+.13*fx*_SEPARATION, y0+_SEPARATION
    ny, nx = exp.science.shape
    if not (-1050 < x0 < nx+1050 and -2350 < y0 < ny+200 and 1100 < y1-y0 < 1600):
        return None
    return _Frame(x0, y0, x1, y1)


def _halo_frame(exp, ra, dec):
    """Project order two independently. Both lower anchors can be missing."""
    ref = _reference(exp, ra, dec)
    if ref is None:
        return None
    model, detector, xy, _ = ref
    trace = model.trace(detector, *xy, order=2, wavelength=np.arange(10000., 20001., 500.),
                        output_detector=exp.detector)
    return halo.frame(trace, exp.science.shape)


def _blocks(science, valid):
    """4 × 4 pixel medians. Masked cells never enter either fit."""
    ny, nx = np.array(science.shape)//_BLOCK
    a = np.where(valid, science, np.nan)[:ny*_BLOCK, :nx*_BLOCK]
    cells = a.reshape(ny, _BLOCK, nx, _BLOCK).transpose(0, 2, 1, 3).reshape(ny, nx, -1)
    result = np.median(cells, axis=-1)
    partial = ~np.isfinite(result) & (np.isfinite(cells).sum(axis=-1) >= _BLOCK**2//2)
    result[partial] = np.nanmedian(cells[partial], axis=-1)
    return result


def _grid(region, frame):
    rows, cols = region
    x = np.arange(cols.start, cols.stop)*_BLOCK + (_BLOCK-1)/2.
    y = np.arange(rows.start, rows.stop)*_BLOCK + (_BLOCK-1)/2.
    return frame.coordinates(x[None, :], y[:, None])


@cache
def _templates():
    with files(__package__).joinpath("references", _TEMPLATE).open("rb") as stream:
        with np.load(stream) as data:
            t = data["wing"].astype(float)
    pyramid = []
    for scale in (5., 2., .75):
        blurred = ndi.gaussian_filter(t, scale)
        dy, dx = np.gradient(blurred, _BLOCK)
        pyramid.append((blurred, dx, dy))
    return t, pyramid


def _sample(template, u, v):
    # The calibration stores one mirrored wing, from v=-240 upward.
    return ndi.map_coordinates(template, [(v+240.)/_BLOCK, abs(u)/_BLOCK], order=1)


def _warp(u, v, part, p):
    x, y = u/600., (v-part*_SEPARATION)/600.
    return u+p[0]+p[2]*x+p[3]*y, v+p[1]+p[4]*x+p[5]*y


@dataclass
class _Fit:
    parameters: np.ndarray
    amplitude: float
    fraction: float
    contrast: float
    accepted: bool


def _edge_contrast(image, u, v, part, parameters, noise):
    """Measure model amplitude across the edges on a separate sampling grid.

    Differences along detector Y remove a constant background and largely
    cancel the continuum of crossing spectra. The robust contrast score is
    a detection statistic. Adjacent pairs are correlated.
    """
    a, b, z = (x[2::3, 2::3] for x in (u, v, image))
    m = _sample(_templates()[0], *_warp(a, b, part, parameters))
    lo, hi = (640., 2200.) if part else (-225., 600.)
    good = np.isfinite(z) & (abs(a)>85) & (abs(a)<880) & (b>lo) & (b<hi)
    gap = 8  # 96 detector pixels
    delta = m[gap:] - m[:-gap]
    keep = good[gap:] & good[:-gap] & (abs(delta) > .55)
    if keep.sum() < 60:
        return 0., 0.
    ratio = (z[gap:]-z[:-gap])[keep]/delta[keep]
    amp = np.median(ratio)
    scatter = max(.5*noise, 1.4826*np.median(abs(ratio-amp)))
    return amp, amp*np.sqrt(len(ratio))/scatter


def _fit(image, u, v, part, noise):
    """Robust affine alignment of a wing with a free local sky plane.

    Fit on a 12-pixel grid and check the improvement on interleaved cells.
    Exclude the bright parent's trace. Only the nonnegative template term
    contributes to the contamination model.
    """
    t, pyramid = _templates()
    lo, hi = (730., 2180.) if part else (-220., 600.)
    selection = (np.isfinite(image) & (abs(u) > 85) & (abs(u) < 940) & (v > lo) & (v < hi))

    def samples(offset):
        grid = np.s_[offset::3, offset::3]
        keep = selection[grid]
        return tuple(a[grid][keep] for a in (u, v, image))

    a, b, z = samples(0)
    m = _sample(t, a, b)
    if np.sum(m > .4) < 100 or np.sum(m < .05) < 100:
        return None
    x, y = a/600., (b-part*_SEPARATION)/600.
    p = np.zeros(6)
    edge, score = _edge_contrast(image, u, v, part, p, noise)
    if score < 3.:
        return _Fit(p, 0., 1., score, False)
    bg = np.array([np.median(z[m < .05]), 0., 0.])
    amp = max(edge, np.median((z[m > .4]-bg[0])/m[m > .4]))
    # Regularize shifts and changes in scale/shear (pixels per 600 pixels)
    # so a cropped wing cannot drift to an unrelated bright spectrum.
    prior = 10./np.square([12., 12., 16., 12., 16., 18.])
    for smooth, tx, ty in pyramid:
        for _ in range(6):
            uu, vv = _warp(a, b, part, p)
            m = _sample(smooth, uu, vv)
            err = z - (bg[0]+bg[1]*x+bg[2]*y+amp*m)
            dx = _sample(tx, uu, vv)*np.sign(uu)*amp
            dy = _sample(ty, uu, vv)*amp
            jac = np.array([dx, dy, dx*x, dx*y, dy*x, dy*y, m, np.ones_like(x), x, y])
            # Cauchy weights tolerate vertical traces and overlapping stars.
            scale = 2.5*noise + .16*amp*(m+.3)
            weighted = jac/(scale**2 + (err/1.6)**2)
            lhs, rhs = weighted@jac.T, weighted@err
            lhs[:6, :6] += np.diag(prior)
            rhs[:6] -= prior*p
            try:
                step = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(step).all():
                return None
            p = np.clip(p+np.clip(step[:6], -12., 12.), -40., 40.)
            amp = max(0., amp+step[6])
            bg += step[7:]
            if np.max(abs(step[:6])) < .05:
                break

    edge, score = _edge_contrast(image, u, v, part, p, noise)
    # A bright neighbour can bias the local pedestal on a partial arc.
    # Fall back to the edge contrast for a weak or discrepant fit.
    if edge > 0.:
        amp = np.clip(amp, .8*edge, 1.45*edge) if amp > noise else edge
    a, b, z = samples(1)
    m = _sample(t, *_warp(a, b, part, p))
    check = m > .35
    if check.sum() < 100:
        return None
    signal = z - (bg[0] + bg[1]*a/600. + bg[2]*(b-part*_SEPARATION)/600.)
    frac = np.median(abs(signal[check]-amp*m[check]))/max(noise, np.median(abs(signal[check])))
    accepted = edge > .15*noise and (score >= 8. or (score >= 5. and frac < .65))
    return _Fit(p, amp, frac, score, bool(accepted))


def _refine(image, prior, sky, noise):
    """Estimate the local surface brightness along a predicted ridge.

    Use disjoint bands 16–32 pixels on either side in detector X. This
    keeps a narrow spectrum out of its own local brightness estimate.
    The template sets the support, the slope, a flux ceiling and the
    fallback prediction for missing or low signal-to-noise samples.
    """
    fy, fx = np.gradient(ndi.gaussian_filter(prior, 3.))
    slope = -ndi.gaussian_filter(fx*fy, 3.)/(ndi.gaussian_filter(fy*fy, 3.) + .0001*noise**2)
    slope = np.clip(slope, -1.2, 1.2)
    iy, ix = np.nonzero(prior > 0)
    local = prior.copy()
    # Limit temporary storage for crowded detectors.
    dx = np.r_[-8:-3, 4:9][:, None]
    for start in range(0, len(ix), 50000):
        x, y = ix[start:start+50000], iy[start:start+50000]
        z = ndi.map_coordinates(image, [y+dx*slope[y, x], x+dx], order=1, cval=np.nan)
        ok = np.isfinite(z).sum(axis=0) >= 6
        if ok.any():
            local[y[ok], x[ok]] = np.nanmedian(z[:, ok], axis=0) - sky
    ceiling = 2.*prior + .8*ndi.gaussian_filter(prior, 5.)
    local = ndi.gaussian_filter(np.clip(local, 0., ceiling), .85)
    blend = _ramp(prior, 0., 3.*noise)
    return prior + blend*(local-prior)


def _solve(image, frames, adaptive):
    """Fit overlapping bright stars by updating one prediction at a time."""
    total = np.zeros_like(image, dtype=float)
    pieces = {}
    diagnostics = {}
    if not frames or not np.isfinite(image).any():
        return total, diagnostics
    diffs = np.diff(image, axis=0)
    pairs = np.isfinite(diffs)
    if not pairs.any():
        return total, diagnostics
    noise = max(float(1.05*np.median(abs(diffs[pairs]))), 1.e-6)
    template, _ = _templates()
    for _ in range(2 if len(frames) > 1 else 1):
        for star, frame in frames.items():
            region = frame.region(image.shape)
            u, v = _grid(region, frame)
            total[region] -= pieces.pop(star, 0.)
            residual = image[region]-total[region]
            piece = np.zeros_like(u)
            blend = _ramp(v, 450., 860.)
            for part in (0, 1):
                fit = _fit(residual, u, v, part, noise)
                diagnostics[star, part] = fit
                if fit is not None and fit.accepted:
                    m = _sample(template, *_warp(u, v, part, fit.parameters))
                    piece += fit.amplitude*m*(blend if part else 1.-blend)
            # Do not learn or subtract a narrow parent trace.
            piece *= _ramp(abs(u), 18., 68.)
            if piece.any():
                pieces[star] = piece
                total[region] += piece
    total[total < 1.e-10] = 0.
    if adaptive and total.any():
        outside = image[(total == 0) & np.isfinite(image)]
        if len(outside) > 100:
            sky = np.percentile(outside, 25) + .85*noise
            total = _refine(image, total, sky, noise)
    return total, diagnostics


def _render(grid, shape):
    """Return a smooth model on the original zero-based detector pixel grid."""
    coords = [(np.arange(n)+.5)/_BLOCK-.5 for n in shape]
    model = np.zeros(shape, dtype=np.float32)
    for start in range(0, shape[0], 256):
        y = coords[0][start:start+256, None]
        ndi.map_coordinates(grid, np.broadcast_arrays(y, coords[1]), output=model[start:start+256],
                            order=1, mode="nearest")
    return model


def _anchors(stars, frames):
    result = stars.copy()
    for field in ("x0", "y0", "x1", "y1"):
        result[field] = np.array([getattr(frames.get(s), field, np.nan) for s in stars["star"]], float)
    return result


def _report(stars, frames, fits_by_star):
    result = _anchors(stars["star", "ra", "dec", "x", "y", "g_mag", "epoch"], frames)
    for part in (0, 1):
        fitted = [fits_by_star.get((s, part)) for s in stars["star"]]
        result[f"used{part}"] = np.array([f is not None and f.accepted for f in fitted], bool)
        result[f"amp{part}"] = np.array([np.nan if f is None else f.amplitude for f in fitted], float)
        result[f"frac{part}"] = np.array([np.nan if f is None else f.fraction for f in fitted], float)
        result[f"score{part}"] = np.array([np.nan if f is None else f.contrast for f in fitted], float)
        result[f"warp{part}"] = np.array([np.full(6, np.nan) if f is None else f.parameters
                                         for f in fitted], float).reshape(-1, 6)
    return result


def _photometric_model(stars, frames, shape, image=None, adaptive=False, halos=None, *, shape_fit=False):
    """Make the catalogue prediction, then fit shifts and gains on 4 × 4 cells.

    The adaptive option here reproduces the original four-pixel validation.
    The public hybrid model refines the fronts after rendering instead.
    """
    halos = {} if halos is None else halos
    catalog = _anchors(stars, frames)
    for field in ("x2", "y2"):
        catalog[field] = np.array([getattr(halos.get(s), field, np.nan) for s in stars["star"]], float)
    catalog["used2"] = np.zeros(len(stars), dtype=bool)
    catalog["adjust2"] = np.full((len(stars), 3), np.nan)
    catalog["sed_source"] = np.full(len(catalog), "none", dtype="U6")
    catalog["sed_jy"] = np.zeros((len(catalog), len(WAVE)))
    catalog["sed_jy"].unit = "Jy"
    if shape_fit:
        catalog["used_inner"] = np.zeros(len(catalog), dtype=bool)
    for k in (0, 1):
        catalog[f"used{k}"] = np.zeros(len(catalog), dtype=bool)
        catalog[f"adjust{k}"] = np.full((len(catalog), 9), np.nan)

    total = np.zeros(shape, dtype=np.float32)
    pieces = []
    diffuse = []
    for i, row in enumerate(catalog):
        frame = frames.get(row["star"])
        outer = halos.get(row["star"])
        if frame is None and outer is None:
            continue
        # A combined infrared measurement must not be assigned to each
        # member of an unresolved pair. Use the individual Gaia colours.
        close = np.hypot(stars["x"]-row["x"], stars["y"]-row["y"]) < 20.
        blended = np.count_nonzero(close & (stars["g_mag"] < row["g_mag"]+4.)) > 1
        mags = () if blended else (row["j_m"], row["h_m"], row["k_m"])
        sed, source = continuum(row["g_mag"], row["bp_rp"], *mags)
        if source == "none":
            continue
        catalog["sed_source"][i] = source
        catalog["sed_jy"][i] = sed
        if outer is not None:
            region = outer.region(shape, _BLOCK)
            u, v = _grid(region, outer)
            patch = halo.predict(u, v, sed[4])
            if patch.any():
                catalog["used2"][i] = True
                total[region] += patch
                if image is not None:
                    diffuse.append((i, outer, patch))
        if frame is None:
            continue
        region = frame.region(shape)
        u, v = _grid(region, frame)
        piece = response.predict(u, v, row["fx"], row["fy"], sed)
        if shape_fit:
            catalog["used_inner"][i] = inner.blend(piece, u, v, row["fx"], row["fy"], sed)
        if outer is not None:
            _, h = _grid(region, outer)
            piece *= 1.-halo.blend(h)
        if not piece.any():
            continue
        catalog["used0"][i] = np.any((piece > 0) & (v < 870.))
        catalog["used1"][i] = np.any((piece > 0) & (v > 450.))
        total[region] += piece
        if image is not None:
            pieces.append((i, frame, piece))
    if image is None:
        return total, catalog, None
    prediction = total.copy()
    diff = np.diff(image, axis=0)
    pairs = np.isfinite(diff)
    if (pieces or diffuse) and pairs.any():
        noise = max(float(1.05*np.median(abs(diff[pairs]))), 1.e-6)
        for i, frame, piece in pieces:
            region = frame.region(shape)
            u, v = _grid(region, frame)
            residual = image[region]-total[region]+piece
            fit = [response.adjust(residual, piece, u, v, k, noise) for k in (0, 1)]
            for k, params in enumerate(fit):
                if params is not None:
                    catalog[f"adjust{k}"][i] = params
            if any(p is not None for p in fit):
                total[region] += response.apply_adjustment(piece, u, v, fit)-piece
        for i, outer, patch in diffuse:
            region = outer.region(shape, _BLOCK)
            u, v = _grid(region, outer)
            params = halo.adjust(image[region]-total[region]+patch, patch, u, v, noise)
            if params is not None:
                catalog["adjust2"][i] = params
                gain = params[0]+params[1]*abs(u)/500.+params[2]*v/750.
                total[region] += patch*np.clip(gain, -.95, 1.5)
        total = np.maximum(total, 0.)
        if adaptive:
            total = response.refine(image, total, noise)
    return total, catalog, prediction


@dataclass
class CrossOrderResult:
    """Model and corrected rates in DN/s with stellar diagnostics.

    Hybrid runs also return the original catalogue prediction in prediction.
    In predict mode the model itself is that prediction.
    """

    model: np.ndarray
    cleaned: np.ndarray
    stars: Table
    exposure: Path
    detector: str
    adaptive: bool
    max_mag: float
    valid: np.ndarray
    method: str = "empirical"
    prediction: np.ndarray | None = None
    sky: np.ndarray | None = None

    @property
    def used(self):
        """Stars contributing a bow or a diffuse halo to the detector."""
        used = self.stars["used0"] | self.stars["used1"]
        for key in ("used2", "used_wide"):
            if key in self.stars.colnames:
                used |= self.stars[key]
        return used

    def write(self, filename, *, overwrite=False):
        """Write a primary model compatible with roman-wfi-extract --contamination."""
        if Path(filename).resolve() == self.exposure.resolve():
            raise ValueError("Refusing to overwrite the input exposure.")
        primary = fits.PrimaryHDU(self.model)
        reference = _TEMPLATE if self.method == "empirical" else response.REFERENCE
        primary.header.update(BUNIT="DN/s", IMTYPE="CROSSORD", EXPOSURE=self.exposure.name, DETECTOR=self.detector,
                              DISPERSE="G150", TEMPLATE=reference, OPTSHA=gdps.OPTMODEL_SHA256, XOMETHOD=self.method,
                              ADAPTIVE=self.adaptive, GLIMIT=self.max_mag)
        clean = fits.ImageHDU(self.cleaned, name="CLEAN")
        clean.header["BUNIT"] = "DN/s"
        clean.header.add_history("L2 rate minus primary cross-order model. Retain the original ERR and DQ.")
        clean.header.add_history("Uncertainty in the model has not been propagated.")
        valid = fits.ImageHDU(self.valid.astype(np.uint8), name="VALID")
        valid.header["MASKDEF"] = "1 = eligible for model estimation, 0 = excluded"
        stars = fits.BinTableHDU(self.stars, name="STARS")
        hdus = [primary, clean, valid, stars]
        if self.method != "empirical":
            primary.header["HALOREF"] = halo.REFERENCE
            if "used_wide" in self.stars.colnames:
                primary.header["BRIGHTRF"] = bright.REFERENCE
            if "used_inner" in self.stars.colnames:
                primary.header["INNERRF"] = inner.REFERENCE
            if "used_stack" in self.stars.colnames:
                primary.header["STACKREF"] = stack.REFERENCE
                primary.header["STACKID"] = str(self.stars["star"][self.stars["used_stack"]][0])
            primary.header["FRONTPIX"] = (2 if self.adaptive else 0, "Front refinement cell size in pixels")
            for i, wave in enumerate(WAVE):
                stars.header[f"SEDWAV{i}"] = (wave, "Wavelength in microns of sed_jy sample")
        if self.prediction is not None:
            prior = fits.ImageHDU(self.prediction, name="PREDICT")
            prior.header["BUNIT"] = "DN/s"
            hdus.append(prior)
        if self.sky is not None:
            sky = fits.ImageHDU(self.sky, name="SKY")
            sky.header.update(BUNIT="DN/s", SKYTYPE="ABSOLUTE", SKYSUB=False)
            sky.header.add_history("Smooth sky fitted to CLEAN. Subtract from CLEAN at most once.")
            hdus.append(sky)
        fits.HDUList(hdus).writeto(filename, checksum=True, overwrite=overwrite)


def _model_exposure(exp, catalogue, max_mag, adaptive, mask, method="empirical", twomass=None,
                    *, wide_field=True, shape_fit=True, background=False, residual_star=None):
    if exp.element != "G150":
        raise ValueError("Cross-order templates are calibrated for G150 grism exposures only.")
    if not np.isfinite(max_mag) or not 0 < max_mag <= 18:
        raise ValueError("The Gaia G magnitude limit must be positive and at most 18.")
    if method not in ("auto", "predict", "hybrid", "empirical"):
        raise ValueError("Choose auto, predict, hybrid or empirical for method.")
    if twomass is False:
        twomass = None
    if twomass is not None and method == "empirical":
        raise ValueError("The empirical method does not use 2MASS photometry.")
    stars = _candidates(exp, catalogue, max_mag=max_mag, max_ruwe=None,
                        margin=2200 if method == "empirical" else 3200, limit=None,
                        photometry=method != "empirical", twomass=twomass)
    if method != "empirical" and len(stars):
        bands = np.isfinite([stars[k] for k in ("j_m", "h_m", "k_m")]).sum(axis=0)
        usable = np.isfinite(stars["bp_rp"]).any() or (bands >= 2).any()
        if method == "auto":
            method = "hybrid" if usable else "empirical"
        elif not usable:
            raise ValueError("Predicting cross orders requires Gaia BP-RP or at least two 2MASS bands.")
    elif method == "auto":
        method = "empirical"
    if residual_star is not None and not (method == "hybrid" and adaptive and shape_fit and wide_field):
        raise ValueError("A residual star requires adaptive hybrid fitting and a photometric catalogue.")
    frames = {}
    halos = {}
    for row in stars:
        frame = _project(exp, row["ra"], row["dec"])
        if frame is not None:
            frames[row["star"]] = frame
        if method != "empirical":
            outer = _halo_frame(exp, row["ra"], row["dec"])
            if outer is not None:
                halos[row["star"]] = outer
    valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
    if mask is not None:
        if np.shape(mask) != valid.shape:
            raise ValueError("The exclusion mask must match the exposure shape.")
        valid &= ~np.asarray(mask, dtype=bool)
    image = None if method == "predict" else _blocks(exp.science, valid)
    wide = None
    if method == "empirical":
        grid, diagnostics = _solve(image, frames, adaptive)
        table = _report(stars, frames, diagnostics)
        prediction = None
    else:
        if len(stars):
            stars["fx"], stars["fy"] = gdps.field_angles(exp, stars["ra"], stars["dec"])
        shape = tuple(n//_BLOCK for n in exp.science.shape)
        grid, table, prior = _photometric_model(stars, frames, shape, image, halos=halos,
                                                shape_fit=wide_field and shape_fit)
        if wide_field:
            wide = bright.project(table, frames, shape, _BLOCK)
        if wide is not None:
            grid = wide.extend(grid)
            if prior is not None:
                prior = wide.extend(prior)
        prediction = _render(prior, exp.science.shape) if prior is not None else None
    model = _render(grid, exp.science.shape)
    if method == "hybrid" and adaptive and grid.any():
        differences = np.diff(image, axis=0)
        pairs = np.isfinite(differences)
        if pairs.any():
            noise = max(float(1.05*np.median(abs(differences[pairs]))), 1.e-6)
            sky = None if wide is None else wide.sky(image, grid, noise)
            fitted = fronts.refine(exp.science, valid, model, noise, wide=wide, sky=sky,
                                   shape_fit=shape_fit)
            if wide is not None:
                # Bring just the high-resolution correction back to the
                # coarse grid, excluding any partial cells at the edges.
                ny, nx = grid.shape
                section = np.s_[:ny*_BLOCK, :nx*_BLOCK]
                change = (fitted[section]-model[section]).reshape(ny, _BLOCK, nx, _BLOCK)
                total = grid+change.mean(axis=(1, 3))
                correction = wide.correction(image, total, noise, sky)
                fitted = np.maximum(0., fitted+_render(correction, fitted.shape))
                if shape_fit:
                    fitted = fronts.residual_rays(exp.science, valid, fitted, noise, wide, sky)
            model = fitted
    result = CrossOrderResult(model, exp.science-model, table, exp.path, exp.detector,
                              adaptive and method != "predict", max_mag, valid, method, prediction)
    if residual_star is not None:
        result.model += stack.update(result, residual_star, stack.profile())
        result.cleaned = exp.science-result.model
        table["used_stack"] = table["star"] == str(residual_star)
    if background:
        result.sky = estimate_background(result.cleaned, valid)
    return result


def model_cross_orders(filename, *, catalogue=None, max_mag=14., adaptive=True, mask=None,
                       method="auto", twomass=None, background=False, protect=None, protect_radius=8.,
                       residual_star=None):
    """Fit bright-star cross orders to a single G150 L2 exposure.

    Use a Gaia file or Astropy table including off-detector stars, or omit
    catalogue to query Gaia DR3. Pixels flagged in the L2 DQ or True in
    mask are excluded from estimation. The model also predicts through
    these gaps. Keep the original L2 DQ and ERR when using the result.
    With Gaia BP-RP or matched 2MASS magnitudes, auto uses hybrid mode,
    otherwise it uses the empirical fit. Use method="predict" for a model
    independent of science pixels. For bright stars the prediction includes
    wide diffuse wings. Hybrid fits the bow geometry and gains, then refines
    fronts and diffuse light. Set adaptive=False to disable local refinement.
    Supply a 2MASS table/path via twomass or True to query IRSA.
    With background=True, also fit a separate absolute sky to cleaned.
    This estimate always uses pixels, even in predict mode. Use cleaned-sky
    only if diffuse emission is unwanted. Mask science targets in the fit.
    Pass protect=[(ra_deg, dec_deg), ...] to mask the predicted first-order
    traces with a radius in native pixels, in addition to the input mask.
    Experimental residual_star selects one bright catalogue source ID for
    a further fit to recurring inner ridges. Requires adaptive hybrid mode.
    """
    with open_exposure(filename) as exp:
        if protect is not None:
            from .cross_order_masks import target_mask
            exclusion = target_mask(exp, protect, radius=protect_radius)
            if mask is not None:
                if np.shape(mask) != exclusion.shape:
                    raise ValueError("The exclusion mask must match the exposure shape.")
                exclusion |= np.asarray(mask, dtype=bool)
            mask = exclusion
        return _model_exposure(exp, catalogue, max_mag, adaptive, mask, method, twomass,
                               background=background, residual_star=residual_star)
