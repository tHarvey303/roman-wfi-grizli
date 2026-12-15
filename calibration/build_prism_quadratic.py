"""Fit the first-order P127 quadratics and validate on independent exposures."""

import argparse
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np
from scipy.spatial import ConvexHull
import yaml

from build_maps import CONTEXT, DETECTORS, pairs
from prism_quadratic import CONVENTION, MODEL, basis, load_coefficients
from prism_stars import clean


def read_matches(path):
    rows = Table.read(path)
    if not np.all(rows["optmodel_sha256"] == MODEL.sha256):
        raise ValueError(f"{path} has a different base model.")
    rows["frame"] = [s.rsplit("_", 3)[0] for s in rows["file"]]
    rows["chip"] = [DETECTORS.index(d) for d in rows["detector"]]
    return rows


def fit(stars, terms=6):
    """Solve detector polynomials jointly with mean-zero exposure translations."""
    frames, idx = np.unique(stars["frame"], return_inverse=True)
    ncoef = len(DETECTORS)*terms
    design = np.zeros((len(stars), ncoef + len(frames) - 1))
    columns = np.asarray(stars["chip"])[:, None]*terms + np.arange(terms)
    design[np.arange(len(stars))[:, None], columns] = basis(stars["x"], stars["y"])[:, :terms]
    # The last exposure's translation is minus the sum of all the others.
    design[:, ncoef:] = np.eye(len(frames))[idx, :-1] - (idx == len(frames)-1)[:, None]
    values = pairs(stars, "middle_raw", "dy")
    weights = np.ones((len(stars), 1))
    for _ in range(6):
        coeff, _, rank, _ = np.linalg.lstsq(design * weights, values * weights, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("Degenerate SCA or pointing fit.")
        distance = np.linalg.norm((values - design @ coeff) / [.2, 1.5], axis=1)
        weights = np.maximum(1., distance[:, None])**-.5
    shifts = np.vstack((coeff[ncoef:], -coeff[ncoef:].sum(axis=0)))
    return coeff[:ncoef].reshape(len(DETECTORS), terms, 2), Table(
        dict(frame=frames, dx=shifts[:, 0], dy=shifts[:, 1]))


def write_proposal(path, stars, coeff):
    dates = sorted(set(map(str, stars["date"])))
    meta = dict(status="PROPOSED", optical_element="prism", optmodel=MODEL.path.name,
                optmodel_sha256=MODEL.sha256, context=CONTEXT, training_dates=dates,
                pointing="separate exposure translation with zero mean over the training exposures")
    detectors = {}
    for i, block in enumerate(coeff, 1):
        detectors[i] = dict(dx_pix=block[:, 0].round(8).tolist(), dy_pix=block[:, 1].round(8).tolist(),
                            pedigree=f"INFLIGHT {dates[0]} {dates[-1]}")
    optical = dict(trace_correction_convention=CONVENTION, trace_corrections={"1": detectors})
    with path.open("x") as stream:
        stream.write("# Experimental P127 +1 overlay. Same-SCA, undispersed source coordinates only.\n"
                     "# u = (x_sca - 2044.5)/2044, v = (y_sca - 2044.5)/2044 for 1-based x_sca, y_sca.\n"
                     "# Add one translation after convert_mpa_to_sca. Do not combine with the static map.\n")
        yaml.safe_dump(dict(roman=dict(meta=meta, optical_model=optical)), stream,
                       sort_keys=False, default_flow_style=None, width=120)


def predict(stars, coeff):
    design = basis(stars["x"], stars["y"])[:, :coeff.shape[1]]
    return np.einsum("ni,nij->nj", design, coeff[stars["chip"]])


def validate(test, train, quadratic, affine, field):
    """Estimate pointing on the other detectors for every detector being scored."""
    if set(test["frame"]) & set(train["frame"]):
        raise ValueError("Training exposures in the test sample.")
    stars = clean(test)
    stars["field"] = field
    stars["new_id"] = ~np.isin(stars["star"], train["star"])
    measured = pairs(stars, "middle_raw", "dy")
    predictions = {"affine": predict(stars, affine), "registered": pairs(stars, "map_x", "map_y"),
                   "quad": predict(stars, quadratic)}
    for name, predicted in predictions.items():
        residual = measured - predicted
        shift = np.empty_like(residual)
        for frame in np.unique(stars["frame"]):
            ii = np.flatnonzero(stars["frame"] == frame)
            chips = np.asarray(stars["chip"])[ii]
            for chip in np.unique(chips):
                anchors = ii[chips != chip]
                if len(anchors) < 3:
                    raise ValueError(f"Too few external pointing anchors in {frame}.")
                shift[ii[chips == chip]] = np.median(residual[anchors], axis=0)
        stars[name + "_x"], stars[name + "_y"] = (residual - shift).T
        if name == "quad":
            stars["static_x"], stars["static_y"] = residual.T
            stars["point_x"], stars["point_y"] = shift.T
    return stars


def report(training, results):
    rows = []
    for detector in DETECTORS:
        train = training[training["detector"] == detector]
        hull = ConvexHull(pairs(train, "x", "y"))
        row = dict(detector=detector, train=len(train), train_ids=len(set(train["star"])),
                   area_pct=round(100*hull.volume/4088**2, 1))
        for field in ("edfn", "pfac"):
            t = results[(results["detector"] == detector) & (results["field"] == field)]
            row[field + "_n"] = len(t)
            row[field + "_ids"] = len(set(t["star"]))
            row[field + "_new"] = int(t["new_id"].sum())
            errors = abs(pairs(t, "quad_x", "quad_y"))
            for prefix, percentile in (("med", 50), ("p90", 90)):
                for axis, value in zip("xy", np.percentile(errors, percentile, axis=0)):
                    row[f"{field}_{prefix}_{axis}"] = round(value, 4)
            row[field + "_tilt"] = round(np.median(t["red_raw"] - t["blue_raw"]), 4)
        rows.append(row)
    return Table(rows=rows)


def summarize(label, stars):
    print(label, len(stars), "spectra,", len(set(stars["star"])), "Gaia IDs,",
          len(set(stars["frame"])), "frames,", len(set(stars["detector"])), "SCAs")
    for method in ("static", "affine", "quad", "registered"):
        delta = pairs(stars, method + "_x", method + "_y")
        print(method, "median / p90 absolute X,Y", np.percentile(abs(delta), [50, 90], axis=0).round(4).tolist())


def build(inputs, output):
    train = read_matches(inputs / "train.csv")
    stars = clean(train)
    coeff, shifts = fit(stars)
    affine, _ = fit(stars, terms=3)
    output.mkdir(exist_ok=True, parents=True)
    reference = output / "prism_quadratic.yaml"
    write_proposal(reference, stars, coeff)
    # Score the serialized reference, including its rounding and detector keys.
    proposal = load_coefficients(reference)
    np.testing.assert_allclose(proposal, coeff, rtol=0., atol=5.1e-9)
    results = []
    for field in ("edfn", "pfac"):
        test = read_matches(inputs / (field + ".csv"))
        scored = validate(test, train, proposal, affine, field)
        summarize(field, scored)
        if field == "edfn":
            summarize("edfn new stars", scored[scored["new_id"]])
        elif not np.all(scored["new_id"]):
            raise ValueError("PFAC overlaps the EDF-N training sample.")
        results.append(scored)
    validation = vstack(results)
    report(stars, validation).write(output / "prism_quadratic_validation.csv")
    validation.write(output / "residuals.csv")
    shifts.write(output / "training_shifts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="directory with train.csv, edfn.csv and pfac.csv")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the proposal and residuals")
    args = parser.parse_args()
    build(args.inputs, args.output)
