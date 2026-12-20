"""Find bright order-zero anchors or audit the frozen G150 field selection.

The default mode checks the 38 files in cross_fields.csv, either flat in ROOT
or under ROOT/PROGRAM/L2. With --discover, search the supplied L2 files
against a local Gaia catalogue. Neither mode downloads or fits image data.
See CROSS_FIELDS.md for selection, coverage and photometry details.
"""
import argparse
import csv
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_orders as co, gdps
from roman_wfi_grizli.cross_order_sed import continuum
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent
MARGIN = 3200
# Intersection of the Gaia and 2MASS search cones, in degrees. The last
# cone covers the northern edge of the 1048 WFI12 exposure.
CONES = ((204.7, 70.3, 1.13), (140.3, 81.7, 1.13), (268.813, 65.286, 1.10),
         (14., -70.34, 1.12), (272.95, 65.6, 1.48), (271.4, 66.9, .76))


def check_coverage(exp):
    """Check all four expanded detector corners against a single search cone."""
    ny, nx = exp.science.shape
    x, y = np.meshgrid([-.5-MARGIN, nx-.5+MARGIN], [-.5-MARGIN, ny-.5+MARGIN])
    corners = SkyCoord(*exp.wcs(x, y, with_bounding_box=False), unit="deg")
    for ra, dec, radius in CONES:
        if np.all(corners.separation(SkyCoord(ra, dec, unit="deg")).deg < radius):
            return
    raise ValueError(f"{exp.path.name} extends outside the catalogue searches")


def find(exp, catalogue, *, saturation=False):
    """Return all candidate IDs and stars brighter than 0.34 Jy at H."""
    stars = co._candidates(exp, catalogue, max_mag=14., max_ruwe=None,
                           margin=MARGIN, limit=None, photometry=True)
    if saturation:
        from roman_datamodels.dqflags import pixel

        sy, sx = np.nonzero(np.asarray(exp.dq) & pixel.SATURATED.value)
    rows = []
    for star in stars:
        # Match the blend guard in cross_orders._photometric_model.
        close = np.hypot(stars["x"]-star["x"], stars["y"]-star["y"]) < 20.
        blended = np.count_nonzero(close & (stars["g_mag"] < star["g_mag"]+4.)) > 1
        bands = () if blended else (star["j_m"], star["h_m"], star["k_m"])
        sed, source = continuum(star["g_mag"], star["bp_rp"], *bands)
        if sed[4] <= .34:
            continue
        frame = co._project(exp, star["ra"], star["dec"])
        if frame is None:
            continue
        fx, fy = gdps.field_angles(exp, star["ra"], star["dec"])
        row = dict(file=exp.path.name, star=star["star"], h=-2.5*np.log10(sed[4]/1024.),
                   sed_source=source, pm_missing=star["pm_missing"], fx=fx, fy=fy,
                   x0=frame.x0, y0=frame.y0, x1=frame.x1, y1=frame.y1)
        if saturation:
            u, v = frame.coordinates(sx, sy)
            row["sat_core"] = np.count_nonzero((abs(u) < 200) & (v > -250) & (v < 2350))
        rows.append(row)
    return set(stars["star"]), rows


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(root, catalogue, *, saturation=False):
    """Verify the train/repeat/test split and the detector-space predictions."""
    manifest = records(HERE/"cross_fields.csv")
    targets = {s: [r["star"] for r in manifest if r["sample"] == s]
               for s in ("train", "repeat", "test")}
    if not set(targets["repeat"]) <= set(targets["train"]):
        raise ValueError("A repeat is missing its original training placement")
    primary = targets["train"] + targets["test"]
    if len(set(primary)) != len(primary) or len({r["file"] for r in manifest}) != len(manifest):
        raise ValueError("Repeated primary or file")
    previous = ("response_training", "halo_training", "bright_training",
                "front_holdout", "bright_validation")
    old = {r["star"] for name in previous for r in records(HERE/f"cross_{name}.csv")}
    if old.intersection(primary):
        raise ValueError("A target is present in an earlier calibration or holdout")
    train, test = set(), set()
    rows = []
    for entry in manifest:
        name, sample = entry["file"], entry["sample"]
        path = root/name
        if not path.exists():
            path = root/str(int(name[1:6]))/"L2"/name
        if path.stat().st_size != int(entry["size"]):
            raise ValueError(f"{name} has a different file size")
        with open_exposure(path, lazy=True) as exp:
            check_coverage(exp)
            ids, bright = find(exp, catalogue, saturation=saturation)
        (test if sample == "test" else train).update(ids)
        if len(bright) != int(entry["nbright"]):
            raise ValueError(f"{name} has {len(bright)} bright stars, expected {entry['nbright']}")
        for row in bright:
            row.update(sample=sample, primary=row["star"] == entry["star"])
        target = next((r for r in bright if r["primary"]), None)
        if target is None:
            raise ValueError(f"Missing target in {name}")
        for key in ("x0", "y0", "x1", "y1", "fx", "fy", "h"):
            if not np.isclose(target[key], float(entry[key]), atol=1.e-5, rtol=0.):
                raise ValueError(f"{name} changed {key} to {target[key]}")
        for key in ("sed_source", "pm_missing"):
            if str(target[key]) != entry[key]:
                raise ValueError(f"{name} changed {key} to {target[key]}")
        rows.extend(bright)
    if train & test:
        raise ValueError(f"Gaia IDs shared by calibration and test fields: {sorted(train & test)}")
    if len(train | test) != len(catalogue):
        raise ValueError("Catalogue contains duplicate or unused Gaia IDs")
    print(f"{len(primary)} primary targets, {len(targets['repeat'])} repeats. "
          f"{len(train)} training and {len(test)} test field stars, no common Gaia IDs.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="ROOT, or L2 files with --discover")
    parser.add_argument("--discover", action="store_true", help="Find candidates in other fields")
    parser.add_argument("--catalogue", type=Path, help="Local Gaia table for --discover")
    parser.add_argument("--saturation", action="store_true", help="Also count SATURATED pixels")
    parser.add_argument("-o", "--output", type=Path, help="CSV of all bright placements")
    args = parser.parse_args()
    if args.discover:
        if args.catalogue is None:
            parser.error("--discover needs --catalogue covering the padded detector footprints")
        catalogue = Table.read(args.catalogue)
        result = []
        for path in args.paths:
            with open_exposure(path, lazy=True) as exp:
                if exp.element != "G150":
                    parser.error(f"{path.name} is not G150")
                result.extend(find(exp, catalogue, saturation=args.saturation)[1])
    else:
        if args.catalogue is not None or len(args.paths) != 1:
            parser.error("Pass one data root to audit or use --discover")
        result = audit(args.paths[0], Table.read(HERE/"cross_fields_stars.csv"),
                       saturation=args.saturation)
    if not result:
        print("No bright placements found")
    elif args.output:
        Table(rows=result).write(args.output, format="ascii.csv", overwrite=True)
    elif args.discover:
        Table(rows=result).pprint_all()
