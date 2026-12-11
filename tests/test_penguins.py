from pathlib import Path

import numpy as np
import pandas as pd

from r_to_python_lab.penguins import (
    clean_data,
    fit_mass_model,
    load_penguins_data,
    summary_by_species,
    zscore,
    zscore_by_species,
)

ROOT = Path(__file__).resolve().parents[1]
R_RESULTS = ROOT / "r" / "results"


def load_clean():
    """The cleaned data, as in analysis.R."""
    return clean_data(load_penguins_data(ROOT / "data" / "penguins.csv"))


def test_clean_keeps_333_rows():
    assert load_clean().shape == (333, 8)


def test_clean_does_not_modify_input():
    raw = load_penguins_data(ROOT / "data" / "penguins.csv")
    clean_data(raw)
    assert raw.shape == (344, 8)


def test_summaries_match_r():
    d = load_clean()
    r = pd.read_csv(R_RESULTS / "summaries.csv")
    for var in ["bill_len", "flipper_len", "body_mass"]:
        py = summary_by_species(d, var)
        r_var = r[r["variable"] == var].reset_index(drop=True)
        assert list(py["species"]) == list(r_var["species"])
        np.testing.assert_allclose(py[["n", "mean", "sd", "se"]],
                                   r_var[["n", "mean", "sd", "se"]])


def test_zscore_by_hand():
    # mean 2, sd 1: z-scores -1, 0, 1
    z = zscore(pd.Series([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(z, [-1.0, 0.0, 1.0])


def test_unusual_mass_matches_r():
    d = load_clean()
    z = zscore_by_species(d, "body_mass")
    unusual = d[z.abs() > 2.5]
    r = pd.read_csv(R_RESULTS / "unusual_mass.csv")
    np.testing.assert_allclose(unusual["body_mass"], r["body_mass"])
    np.testing.assert_allclose(z[z.abs() > 2.5], r["body_mass_z"])


def test_mass_model_matches_r():
    py = fit_mass_model(load_clean())
    r = pd.read_csv(R_RESULTS / "mass_model.csv")
    # statsmodels and R name the terms differently
    r_names = {
        "Intercept": "(Intercept)",
        "flipper_len": "flipper_len",
        "species[T.Chinstrap]": "speciesChinstrap",
        "species[T.Gentoo]": "speciesGentoo",
        "sex[T.male]": "sexmale",
    }
    py["term"] = py["term"].map(r_names)
    merged = r.merge(py, on="term", suffixes=("_r", "_py"))
    assert len(merged) == len(r)
    np.testing.assert_allclose(merged["estimate_py"], merged["estimate_r"])
    np.testing.assert_allclose(merged["std_error_py"], merged["std_error_r"])
