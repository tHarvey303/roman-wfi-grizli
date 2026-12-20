"""Stellar continua for the G150 cross-order response, in Jy."""
import io
from urllib.parse import urlencode
from urllib.request import urlopen

from astropy.coordinates import SkyCoord
from astropy.table import Table
import numpy as np


WAVE = np.array([1., 1.10, 1.235, 1.46, 1.662, 1.91])  # microns
_BANDS = np.array([1.235, 1.662, 2.159])
_ZERO = np.array([1594., 1024., 666.7])  # 2MASS zero points in Jy
_MAG = ("j_m", "h_m", "k_m")

# Median BP-RP, G-J, G-H, G-Ks measured on Gaia / 2MASS matches in
# programs 1042 and 1088. Clamp to the sampled colour range.
_LOCUS = np.array([
    [.040, .144, .116, .139], [.285, .426, .487, .515],
    [.421, .618, .752, .783], [.667, .862, 1.098, 1.148],
    [.814, 1.046, 1.356, 1.410], [.974, 1.237, 1.634, 1.702],
    [1.173, 1.501, 2.003, 2.107], [1.369, 1.724, 2.298, 2.435],
    [1.588, 1.945, 2.605, 2.759], [1.759, 2.098, 2.770, 2.914],
    [1.969, 2.266, 2.921, 3.086], [2.303, 2.610, 3.206, 3.430],
    [2.919, 3.021, 3.617, 3.855],
])


def continuum(g, colour, j=np.nan, h=np.nan, k=np.nan):
    """Interpolate a smooth Fnu through JHKs with a colour-temperature prior.

    The Planck shape controls the short extrapolation blueward of J.
    It is an apparent continuum shape, with no dereddening. Missing
    infrared bands follow the stellar locus scaled by the measured bands.
    """
    mags = np.array([j, h, k], dtype=float)
    good = np.isfinite(mags) & (mags > -5.) & (mags < 25.)
    if not np.isfinite(colour):
        if good.sum() < 2:
            return np.zeros_like(WAVE), "none"
        colour = np.interp(g-mags[good][0], _LOCUS[:, 1+np.argmax(good)], _LOCUS[:, 0])
    prior = g - np.array([np.interp(colour, _LOCUS[:, 0], d) for d in _LOCUS.T[1:]])
    if good.any():
        prior += np.median((mags-prior)[good])
    fnu = _ZERO * 10**(-.4*np.where(good, mags, prior))
    temperature = np.interp(colour, [.04, .4, .8, 1.3, 1.8, 2.9],
                            [9500., 7000., 5750., 4600., 3950., 3150.])

    def planck(wave):
        return wave**-3 / np.expm1(14387.77 / (wave*temperature))

    correction = np.interp(np.log(WAVE), np.log(_BANDS), np.log(fnu/planck(_BANDS)))
    return planck(WAVE)*np.exp(correction), ("Gaia", "1band", "2band", "JHK")[good.sum()]


def query_twomass(center, radius):
    """Request bright point sources from the IRSA All-Sky 2MASS catalogue."""
    adql = ("SELECT ra,dec,j_m,h_m,k_m,ph_qual,cc_flg FROM fp_psc "
            "WHERE CONTAINS(POINT('ICRS',ra,dec),"
            f"CIRCLE('ICRS',{center.ra.deg:.8f},{center.dec.deg:.8f},{radius:.8f}))=1 "
            "AND j_m<16")
    params = urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql))
    try:
        with urlopen(f"https://irsa.ipac.caltech.edu/TAP/sync?{params}", timeout=60) as response:
            data = response.read()
        if not data or data.lstrip().startswith(b"<"):
            raise ValueError("expected a 2MASS CSV response")
        return Table.read(io.BytesIO(data), format="ascii.csv")
    except (OSError, ValueError) as exc:
        raise OSError(f"IRSA 2MASS query failed ({exc}). Supply a local catalogue or omit --twomass.") from exc


def _column(table, key):
    columns = {n.lower(): n for n in table.colnames}
    if key not in columns:
        return np.full(len(table), np.nan)
    return np.ma.asarray(table[columns[key]], dtype=float).filled(np.nan)


def match_twomass(coords, table):
    """Match at epoch 2000, rejecting ambiguous, low-quality or flagged matches."""
    if not isinstance(table, Table):
        table = Table.read(table)
    columns = {n.lower(): n for n in table.colnames}
    missing = {"ra", "dec", *_MAG} - columns.keys()
    if missing:
        raise ValueError(f"Missing 2MASS columns: {', '.join(sorted(missing))}")
    result = np.full((len(coords), 3), np.nan)
    use = np.isfinite(_column(table, "ra")) & np.isfinite(_column(table, "dec"))
    for key, value in (("ph_qual", "AAA"), ("cc_flg", "000")):
        if key in columns:
            flags = np.asarray(table[columns[key]], dtype=str)
            use &= (np.char.zfill(flags, 3) == value)
    if not use.any() or not len(coords):
        return result
    subset = table[use]
    stars = SkyCoord(_column(subset, "ra"), _column(subset, "dec"), unit="deg")
    idx, distance, _ = coords.match_to_catalog_sky(stars)
    ok = distance.arcsec < 1.
    if len(coords) > 1:
        _, second, _ = stars.match_to_catalog_sky(coords, nthneighbor=2)
        ok &= second.arcsec[idx] > 2.
    result[ok] = np.column_stack([_column(subset, k) for k in _MAG])[idx[ok]]
    return result
