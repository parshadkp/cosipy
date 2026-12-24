"""Poisson response-folded fits for the NGC 4151 power-law tails."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import sys

import astropy.units as u
from astromodels import SmoothlyBrokenPowerLaw
from iminuit import Minuit
import numpy as np
from numpy.polynomial.legendre import leggauss
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

from agn_binned_sed_fit_utils import JointSEDTemplates, classify_sed_ts_only
from agn_cosi_fit_utils import _hist_values
from cosipy.threeml import BinnedSED
from cosipy.response.integrals import get_integral_values

sensitivity_dir = Path(__file__).resolve().parents[3] / "Sensitivity_calculator"
if str(sensitivity_dir) not in sys.path:
    sys.path.insert(0, str(sensitivity_dir))

from agn_fixed_case_sensitivity import (
    DEFAULT_OUTPUT_ROOT, _fit_specification, _make_shape, _write_histogram_overwrite,
    prepare_case,
)

PAPER_DIR = Path.home() / "Library/CloudStorage/OneDrive-ClemsonUniversity/Papers/AGN_Corona_EC_Revision1"
TARGET_DELTA_TS = 16.0
BREAK_KEV = 500.0
BREAK_TAG = f"{BREAK_KEV / 1000:g}".replace(".", "p") + "MeV"
SCAN_DIR = DEFAULT_OUTPUT_ROOT / f"Case2_Broken_PL_{BREAK_TAG}"
LOW_PHOTON_INDEX = 1.0
BREAK_SCALE = 0.1
HIGH_INDEX_BOUNDS = (-5.0, 1.0)
BACKGROUND_PSEUDOCOUNT = 1e-12
FRACTION_BAND = (100.0, 10000.0)
MEV_BAND = (1000.0, 5000.0)
LOW_TAIL_BAND = (100.0, 400.0)
FLUX_UNIT = u.keV**-1 * u.cm**-2 * u.s**-1
KEV_TO_ERG = u.keV.to(u.erg)
CASE_CUTOFFS = {"2A": 203.0, "2B": 1000.0}
REFERENCE_TAIL_K = {"2A": 8.882653319852058e-7, "2B": 1.464415e-6}


def prepare_broken_tail(case_label, exposure_months=24, *, power_law=False,
                        low_photon_index=LOW_PHOTON_INDEX, positive_background_only=False):
    """Prepare Case 2 fits, optionally restricting likelihood support to positive raw background."""
    case = {
        "case_tag": f"Case{case_label}_Broken_PL",
        "description": f"NGC 4151 Case {case_label} with a non-thermal tail",
        "fit_pivot_keV": 200.0,
        "longitude_deg": 155.077,
        "latitude_deg": 75.063,
        "fov_cut_deg": 60.0,
        "primary": {
            "kind": "cpl", "K": 0.12, "pivot_keV": 1.0, "index": -1.74,
            "cutoff_keV": CASE_CUTOFFS[case_label], "fit_index_free": False,
        },
        "secondary": {"kind": "pl", "pivot_keV": 200.0, "index": -2.8,
                      "K": REFERENCE_TAIL_K[case_label]},
    }

    responses = {}
    prepared = prepare_case(
        case, exposure_months=exposure_months, point_response_cache=responses
    )

    pivot = float(case["fit_pivot_keV"])
    thermal = _make_shape(_fit_specification(case["primary"], pivot))
    unbroken = _make_shape(_fit_specification(case["secondary"], pivot))
    injected_index = unbroken.index.value


    def energy_flux(shape, band):
        integral, _ = quad(
            lambda energy: energy * shape.evaluate_at(energy),
            *band, epsabs=0, epsrel=1e-8,
        )
        return integral * KEV_TO_ERG


    thermal_flux = energy_flux(thermal, FRACTION_BAND)
    reference_tail_flux = energy_flux(unbroken, FRACTION_BAND)

    fit_response = responses["fit"]
    injected_response = responses["injection"]
    em_edges = fit_response.axes["Em"].edges.to_value(u.keV)
    ei_edges = fit_response.axes["Ei"].edges.to_value(u.keV)
    np.testing.assert_allclose(em_edges[[0, -1]], FRACTION_BAND, rtol=0, atol=0.01)
    background_counts = _hist_values(prepared["background_expectation"]).ravel()


    def inject(shape):
        counts_3m = injected_response.get_expectation(shape)
        return _hist_values(counts_3m).ravel() * prepared["exposure_multiplier"]


    thermal_counts = inject(thermal)

    # This continuum response is unpolarized and ordered Ei, Em, Phi, PsiChi.
    if list(fit_response.axes.labels) != ["Ei", "Em", "Phi", "PsiChi"]:
        raise ValueError(f"Unexpected fit response axes: {fit_response.axes.labels}")
    response_matrix = np.ascontiguousarray(
        _hist_values(fit_response).reshape(len(ei_edges) - 1, -1).T
    )
    if response_matrix.shape[0] != background_counts.size:
        raise ValueError("The fit response and data do not cover the same CDS bins.")

    nodes, weights = leggauss(64)
    half_width = 0.5 * np.diff(ei_edges)
    centers = 0.5 * (ei_edges[1:] + ei_edges[:-1])
    quad_energy = centers[:, None] + half_width[:, None] * nodes
    quad_weights = half_width[:, None] * weights

    thermal_index = thermal.index.value
    thermal_k = thermal.K.value
    log_injected_cutoff = np.log(thermal.xc.value)
    photon_power = thermal_k * (quad_energy / pivot) ** thermal_index
    weighted_thermal = quad_weights * photon_power


    def tail_basis(energies, shape):
        if power_law:
            return shape.evaluate_at(energies), np.log(energies / pivot)
        broken = shape
        # The astromodels smooth broken power law has log flux linear in beta
        # when K, pivot, break, smoothness, and the low-energy index are fixed.
        index = broken.beta.value
        step = 0.1 if index + 0.1 <= broken.beta.max_value else -0.1
        base = broken.evaluate_at(energies)
        shifted = broken.evaluate_at(energies, beta=index + step)
        broken.beta.value = index
        return base, np.log(shifted / base) / step


    @lru_cache(maxsize=24)
    def make_template(photon_index):
        index = -photon_index
        if power_law:
            tail = deepcopy(unbroken)
            tail.index.bounds = HIGH_INDEX_BOUNDS
            tail.index.value = index
        else:
            tail = SmoothlyBrokenPowerLaw(
                K=unbroken.K.value, pivot=pivot, beta=injected_index,
                break_energy=BREAK_KEV, break_scale=BREAK_SCALE,
            )
            tail.alpha.min_value = min(tail.alpha.min_value, -low_photon_index)
            tail.alpha.value = -low_photon_index
            tail.beta.bounds = HIGH_INDEX_BOUNDS
            tail.beta.value = index
            tail.alpha.fix = True
            tail.break_energy.fix = True
            tail.K.unit = FLUX_UNIT
            tail.pivot.unit = u.keV
            tail.break_energy.unit = u.keV
        # Use a common reference 0.1–10 MeV flux to condition the scale parameter.
        tail.K.value *= reference_tail_flux / energy_flux(tail, FRACTION_BAND)
        basis, log_slope = tail_basis(quad_energy.ravel(), tail)
        weighted_tail = quad_weights * basis.reshape(quad_energy.shape)
        np.testing.assert_allclose(
            weighted_tail.sum(axis=1), get_integral_values(tail, ei_edges),
            rtol=2e-4, atol=0,
        )
        return {
            "shape": tail,
            "index": index,
            "counts": inject(tail),
            "weighted_tail": weighted_tail,
            "log_slope": log_slope.reshape(quad_energy.shape),
            "reference_mev_flux": energy_flux(tail, MEV_BAND),
            "low_energy_tail_share": energy_flux(tail, LOW_TAIL_BAND) / reference_tail_flux,
        }


    def thermal_weights(log_cutoff):
        argument = quad_energy / np.exp(log_cutoff)
        values = weighted_thermal * np.exp(-argument)
        return values.sum(axis=1), (values * argument).sum(axis=1)


    def tail_weights(index, template):
        log_slope = template["log_slope"]
        values = template["weighted_tail"] * np.exp((index - template["index"]) * log_slope)
        return values.sum(axis=1), (values * log_slope).sum(axis=1)


    np.testing.assert_allclose(
        thermal_weights(log_injected_cutoff)[0],
        get_integral_values(thermal, ei_edges),
        rtol=1e-7, atol=0,
    )
    fit_background = background_counts + BACKGROUND_PSEUDOCOUNT
    fit_support = (background_counts > 0 if positive_background_only
                   else np.ones(background_counts.shape, dtype=bool))
    if not np.any(fit_support):
        raise ValueError("No detector cells have positive template background.")
    supported_background = fit_background[fit_support] if positive_background_only else fit_background
    supported_response = response_matrix[fit_support] if positive_background_only else response_matrix
    background_sum = supported_background.sum()
    response_sum = supported_response.sum(axis=0)
    reference_weights = thermal_weights(log_injected_cutoff)[0]
    BG_STEP = 1e-3  # Fit order-unity changes in background scale in units of 0.001.
    PARAMETER_NAMES = ("thermal_scale", "log_cutoff", "background_shift", "tail_scale", "tail_index")
    PARAMETER_LIMITS = (
        (1e-10 / thermal_k, 1.0 / thermal_k),
        (np.log(100.0), np.log(10000.0)),
        (-999.999, 4000.0),
        (0.0, None),
        HIGH_INDEX_BOUNDS,
    )


    def fit_realization(fraction, template, *, rng=None, counts=None):
        if not 0 <= fraction < 1:
            raise ValueError("The injected non-thermal fraction must lie in [0, 1).")
        injected_scale = (fraction / (1 - fraction)) * thermal_flux / reference_tail_flux
        expectation = background_counts + thermal_counts + injected_scale * template["counts"]
        if counts is None:
            counts = expectation if rng is None else rng.poisson(expectation)
        active = fit_support & (counts > 0)
        area = response_matrix[active]
        bkg = fit_background[active]
        observed = counts[active]
        reference_mu = bkg + area @ reference_weights

        @lru_cache(maxsize=1)
        def evaluate(thermal_scale, log_cutoff, background_shift, tail_scale, tail_index):
            bkg_scale = 1 + BG_STEP * background_shift
            primary, d_primary = thermal_weights(log_cutoff)
            secondary, d_secondary = tail_weights(tail_index, template)
            photon_weights = thermal_scale * primary + tail_scale * secondary
            mu = bkg_scale * bkg + area @ photon_weights
            nll = (
                BG_STEP * background_shift * background_sum
                + response_sum @ (photon_weights - reference_weights)
                - observed @ np.log(mu / reference_mu)
            )
            ratio = observed / mu
            gradient = response_sum - ratio @ area
            return nll, (
                gradient @ primary,
                thermal_scale * (gradient @ d_primary),
                BG_STEP * (background_sum - ratio @ bkg),
                gradient @ secondary,
                tail_scale * (gradient @ d_secondary),
            )

        def optimize(start, *, thermal_only):
            fit = Minuit(
                lambda *parameters: evaluate(*parameters)[0],
                *start,
                grad=lambda *parameters: evaluate(*parameters)[1],
                name=PARAMETER_NAMES,
            )
            fit.errordef = Minuit.LIKELIHOOD
            fit.limits = PARAMETER_LIMITS
            fit.errors = (0.03, 0.1, 1.0, 0.1, 0.15)
            fit.tol = 0.01
            if thermal_only:
                fit.fixed["tail_scale"] = True
                fit.fixed["tail_index"] = True
            fit.migrad()
            if not fit.valid:
                fit.simplex()
                fit.migrad()
            return fit

        template_index = template["index"]
        null = optimize([1, log_injected_cutoff, 0, 0, template_index], thermal_only=True)
        if not null.valid:
            raise RuntimeError(f"Thermal fit did not converge at f_nt={fraction:.5f}.")
        starts = (
            (1, log_injected_cutoff, 0, max(injected_scale, 0.05), template_index),
            (*list(null.values)[:3], max(injected_scale, 0.05), template_index),
        )
        alternatives = [optimize(start, thermal_only=False) for start in starts]
        valid = [result for result in alternatives if result.valid]
        if not valid:
            raise RuntimeError(f"Hybrid fit did not converge at f_nt={fraction:.5f}.")
        alternative = min(valid, key=lambda result: result.fval)
        return {
            "f_nt": float(fraction),
            "injected_scale": injected_scale,
            "template": template,
            "counts": counts,
            "tail_flux_0p1_10_MeV": injected_scale * reference_tail_flux,
            "tail_flux_1_5_MeV": injected_scale * template["reference_mev_flux"],
            "delta_ts": max(0.0, 2 * (null.fval - alternative.fval)),
            "thermal_fit": null,
            "hybrid_fit": alternative,
        }

    def spectral_band(fit, template, energies):
        values = np.asarray(list(fit.values), dtype=float)
        thermal_scale, log_cutoff, background_shift, tail_scale, tail_index = values
        primary, d_primary = thermal_weights(log_cutoff)
        secondary, d_secondary = tail_weights(tail_index, template)
        expectation = (
            (1 + BG_STEP * background_shift) * supported_background
            + supported_response @ (thermal_scale * primary + tail_scale * secondary)
        )
        derivatives = supported_response @ np.column_stack((
            primary, thermal_scale * d_primary, secondary, tail_scale * d_secondary,
        ))
        jacobian = np.column_stack((
            derivatives[:, :2], BG_STEP * supported_background, derivatives[:, 2:],
        ))
        # The singular values of J / sqrt(mu) give the inverse Poisson information
        # without finite-differencing the large absolute count likelihood.
        _, singular_values, right_vectors = np.linalg.svd(
            jacobian / np.sqrt(expectation[:, None]), full_matrices=False
        )
        if singular_values[-1] <= np.finfo(float).eps * singular_values[0]:
            raise RuntimeError("The expected Poisson information is singular at this fit.")
        covariance = (right_vectors.T / singular_values**2) @ right_vectors
        draws = np.random.default_rng(4151).multivariate_normal(
            values, covariance, size=16000, check_valid="raise"
        )
        inside = np.ones(len(draws), dtype=bool)
        for column, (lo, hi) in enumerate(PARAMETER_LIMITS):
            if lo is not None:
                inside &= draws[:, column] >= lo
            if hi is not None:
                inside &= draws[:, column] <= hi
        draws = draws[inside]
        if len(draws) < 1000:
            raise RuntimeError(f"Only {len(draws)} covariance draws are within bounds.")

        reference_tail, log_slope = tail_basis(energies, template["shape"])
        sample_total = (
            draws[:, 0, None] * thermal_k * (energies / pivot)**thermal_index
            * np.exp(-energies / np.exp(draws[:, 1, None]))
            + draws[:, 3, None] * reference_tail
            * np.exp((draws[:, 4, None] - template["index"]) * log_slope)
        ) * (energies**2 * KEV_TO_ERG)
        return values, np.quantile(sample_total, (0.16, 0.84), axis=0), len(draws)


    template = make_template(-injected_index)

    def fit(fraction, *, upper_photon_index=None, rng=None, counts=None):
        """Fit the expected or realized counts for the specified injected tail."""
        fit_template = template
        if upper_photon_index is not None:
            if not -HIGH_INDEX_BOUNDS[1] <= upper_photon_index <= -HIGH_INDEX_BOUNDS[0]:
                raise ValueError("The injected upper photon index must lie within the fitted bounds.")
            fit_template = make_template(upper_photon_index)
        return fit_realization(fraction, fit_template, rng=rng, counts=counts)

    return {
        "prepared": prepared, "thermal": thermal, "template": template,
        "thermal_flux": thermal_flux, "reference_tail_flux": reference_tail_flux,
        "nominal_counts": background_counts + thermal_counts,
        "response_matrix": response_matrix, "fit_background": fit_background,
        "raw_background": background_counts, "fit_support": fit_support,
        "bg_step": BG_STEP, "ei_edges": ei_edges,
        "fit": fit,
        "band": lambda result, energies: spectral_band(result, template, energies),
    }


def scan_poisson_group(analysis, case_label, anchor, n_trials, seed, grid=None, *, output_directory=None):
    """Fit draws at one fraction and evaluate Poisson weights at neighboring fractions."""
    template = analysis["template"]
    counts_per_scale = template["counts"]
    scale_per_odds = analysis["thermal_flux"] / analysis["reference_tail_flux"]
    anchor_scale = scale_per_odds * anchor / (1 - anchor)
    mean = analysis["nominal_counts"] + anchor_scale * counts_per_scale
    visible = (counts_per_scale > 0) & analysis["fit_support"]
    grid = np.arange(1, 1500, dtype=float) / 2000 if grid is None else np.asarray(grid)
    changes = scale_per_odds * grid / (1 - grid) - anchor_scale
    precision = np.sum(counts_per_scale[visible]**2 / mean[visible])
    relative_ess = np.exp(-precision * changes**2)
    supported = relative_ess >= 0.25
    changes, grid, relative_ess = changes[supported], grid[supported], relative_ess[supported]
    kernel = np.log1p(
        (counts_per_scale[visible] / mean[visible])[:, None] * changes
    ).T.copy()
    count_shift = changes * counts_per_scale[visible].sum()

    if output_directory is None:
        output_directory = SCAN_DIR if analysis["fit_support"].all() else SCAN_DIR / "PositiveBackground"
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    filename = output_directory / f"case{case_label}_poisson_{anchor:.4f}_seed{seed}.npz"
    statistics, log_weights = [], []
    if filename.is_file():
        with np.load(filename) as saved:
            np.testing.assert_allclose(saved["grid"], grid, rtol=0, atol=1e-12)
            statistics.extend(saved["ts"])
            log_weights.extend(saved["log_weights"])
    if len(statistics) > n_trials:
        raise ValueError(f"{filename} contains more than the requested {n_trials} trials.")
    seeds = np.random.SeedSequence([4151, 1000, 20261218, int(seed)]).spawn(n_trials)
    first_trial = len(statistics)
    for trial_index, trial_seed in enumerate(seeds[first_trial:], start=first_trial + 1):
        counts = np.random.default_rng(trial_seed).poisson(mean)
        statistics.append(analysis["fit"](anchor, counts=counts)["delta_ts"])
        log_weights.append(kernel @ counts[visible].astype(float) - count_shift)
        if trial_index % 10 == 0 or trial_index == n_trials:
            staged = filename.with_name(f".{filename.name}.tmp.npz")
            np.savez(staged, grid=grid, ts=statistics, log_weights=log_weights,
                     relative_ess=relative_ess, anchor=anchor)
            staged.replace(filename)
            print(f"Case {case_label} at {anchor:.2%}: {trial_index}/{n_trials} trials")
    return filename


def find_poisson_crossing(filenames):
    """Estimate where the probability to exceed the benchmark first reaches 50%."""
    groups = []
    for filename in filenames:
        with np.load(filename) as sample:
            weights = np.exp(sample["log_weights"] - sample["log_weights"].max(axis=0))
            passed = sample["ts"] >= TARGET_DELTA_TS
            effective_size = weights.sum(axis=0)**2 / (weights**2).sum(axis=0)
            relative_ess = sample["relative_ess"]
            good = (effective_size >= len(passed) / 3) & (relative_ess >= 1 / 3)
            groups.append(pd.DataFrame({
                "fraction": np.round(sample["grid"][good], 7),
                "weight": relative_ess[good] * len(passed),
                "pass_probability": (passed @ weights[:, good]) / weights[:, good].sum(axis=0),
            }))
    scan = pd.concat(groups, ignore_index=True)
    scan["weighted_pass_probability"] = scan["weight"] * scan["pass_probability"]
    scan = scan.groupby("fraction", as_index=False)[["weight", "weighted_pass_probability"]].sum()
    scan["pass_probability"] = scan["weighted_pass_probability"] / scan["weight"]
    rates = scan["pass_probability"].to_numpy()
    candidates = np.flatnonzero((rates[:-1] < .5) & (rates[1:] >= .5))
    if rates.size < 2 or rates[0] >= .5 or not candidates.size:
        raise RuntimeError("The tested Poisson groups do not bracket the 50% crossing. "
                           "Add an anchor on the missing side and rerun the scan.")
    i = int(candidates[0])
    bracket = scan["fraction"].iloc[i:i+2].to_numpy()
    return float(np.interp(.5, rates[i:i+2], bracket)), scan, bracket


def representative_seed(analysis, filenames, fraction):
    """Choose a matched-flux trial near the estimated median at the crossing."""
    nearest = None
    for filename in filenames:
        with np.load(filename) as sample:
            if nearest is None or abs(float(sample["anchor"]) - fraction) < nearest[0]:
                nearest = (
                    abs(float(sample["anchor"]) - fraction), filename, sample["ts"],
                    sample["grid"], sample["log_weights"],
                )
    _, filename, statistics, grid, log_weights = nearest
    column = int(np.argmin(abs(grid - fraction)))
    weight = np.exp(log_weights[:, column] - log_weights[:, column].max())
    order = np.argsort(statistics)
    cdf = np.cumsum(weight[order]) / weight.sum()
    middle = int(np.searchsorted(cdf, .5))
    candidates = order[max(0, middle - 5):middle + 6]
    seed_tag = int(filename.stem.rsplit("seed", 1)[1])
    seeds = np.random.SeedSequence([4151, 1000, 20261218, seed_tag]).spawn(len(statistics))
    anchor = float(filename.stem.split("_poisson_")[1].split("_")[0])
    matched = []
    for index in candidates:
        seed = seeds[int(index)]
        counts = matched_poisson_counts(analysis, fraction, anchor, seed)
        distance = abs(analysis["fit"](fraction, counts=counts)["delta_ts"] - TARGET_DELTA_TS)
        matched.append((distance, int(index)))
    _, index = min(matched)
    return seeds[index], f"{seed_tag}-{index + 1}", anchor


def matched_poisson_counts(analysis, fraction, anchor, seed):
    """Couple an anchor draw to the target flux while preserving Poisson marginals."""
    per_odds = analysis["thermal_flux"] / analysis["reference_tail_flux"]
    tail = analysis["template"]["counts"]
    baseline = analysis["nominal_counts"]
    anchor_mean = baseline + per_odds * anchor / (1 - anchor) * tail
    target_mean = baseline + per_odds * fraction / (1 - fraction) * tail
    anchor_counts = np.random.default_rng(seed).poisson(anchor_mean)
    independent = np.random.default_rng(
        np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 1))
    )
    if fraction >= anchor:
        return anchor_counts + independent.poisson(target_mean - anchor_mean)
    retention = np.divide(target_mean, anchor_mean, out=np.zeros_like(target_mean),
                          where=anchor_mean > 0)
    return independent.binomial(anchor_counts, retention)


def save_representative_case(analysis, case_label, fraction, seed, seed_label,
                             *, exposure_months=24, bracket=None, seed_anchor=None):
    """Save the injected and observed count histograms and refit the saved trial."""
    template = analysis["template"]
    reference = analysis["reference_tail_flux"]
    scale = fraction / (1 - fraction) * analysis["thermal_flux"] / reference
    histogram_shape = _hist_values(analysis["prepared"]["source_expectation"]).shape
    background = analysis["prepared"]["background_expectation"]
    thermal_counts = analysis["nominal_counts"] - _hist_values(background).ravel()
    source_counts = (thermal_counts + scale * template["counts"]).reshape(histogram_shape)
    hist = analysis["prepared"]["source_expectation"].copy()
    hist[:] = source_counts
    expected = hist + background
    if seed_anchor is None:
        counts = np.random.default_rng(seed).poisson(_hist_values(expected).ravel())
    else:
        counts = matched_poisson_counts(analysis, fraction, seed_anchor, seed)
    result = analysis["fit"](fraction, counts=counts)
    observed = expected.copy()
    observed[:] = counts.reshape(histogram_shape)

    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"NGC4151_Case{case_label}_BrokenPL_{BREAK_TAG}_{exposure_months}months"
    source_path = SCAN_DIR / f"{stem}_source.hdf5"
    observed_path = SCAN_DIR / f"{stem}_seed{seed_label}.hdf5"
    _write_histogram_overwrite(hist, source_path)
    _write_histogram_overwrite(observed, observed_path)

    tail = template["shape"]
    fit = result["hybrid_fit"]
    manifest = {
        "case": case_label, "exposure_months": exposure_months,
        "thermal_cutoff_keV": CASE_CUTOFFS[case_label], "break_keV": BREAK_KEV,
        "photon_index_low": float(-tail.alpha.value), "photon_index_high": float(-tail.beta.value),
        "break_scale": BREAK_SCALE, "pivot_keV": 200.0,
        "target_delta_ts": TARGET_DELTA_TS, "target_pass_probability": 0.5,
        "f_nt_0p1_10_MeV": fraction,
        "tail_K_200keV": scale * float(tail.evaluate_at(200.0)),
        "tail_dnde_at_break": scale * float(tail.evaluate_at(BREAK_KEV)),
        "tail_dnde_1MeV": scale * float(tail.evaluate_at(1000.0)),
        "tail_to_thermal_200keV": scale * float(tail.evaluate_at(200.0)) / float(analysis["thermal"].evaluate_at(200.0)),
        "tail_flux_0p1_10_MeV": result["tail_flux_0p1_10_MeV"],
        "tail_flux_1_5_MeV": result["tail_flux_1_5_MeV"],
        "tail_share_0p1_0p4_MeV": template["low_energy_tail_share"],
        "representative_trial": seed_label, "representative_delta_ts": result["delta_ts"],
        "thermal_only_cutoff_keV": float(np.exp(result["thermal_fit"].values["log_cutoff"])),
        "hybrid_thermal_cutoff_keV": float(np.exp(fit.values["log_cutoff"])),
        "hybrid_upper_photon_index": float(-fit.values["tail_index"]),
        "hybrid_thermal_K_200keV": float(analysis["thermal"].K.value * fit.values["thermal_scale"]),
        "hybrid_tail_K_200keV": float(tail.K.value * fit.values["tail_scale"]),
        "hybrid_background_scale": float(1 + analysis["bg_step"] * fit.values["background_shift"]),
        "source_expectation_file": str(source_path), "median_data_file": str(observed_path),
    }
    if bracket is not None:
        manifest["lowest_bracket_f_nt"], manifest["highest_bracket_f_nt"] = map(float, bracket)
    filename = SCAN_DIR / f"{stem}.json"
    filename.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest, result


def fitted_components(analysis, result):
    """Build the fitted shapes used for plotting and for the response-bin SED."""
    fit = result["hybrid_fit"]
    thermal = deepcopy(analysis["thermal"])
    tail = deepcopy(result.get("template", analysis["template"])["shape"])
    thermal.K.value *= fit.values["thermal_scale"]
    thermal.xc.value = np.exp(fit.values["log_cutoff"])
    tail.K.value *= fit.values["tail_scale"]
    index = tail.beta if isinstance(tail, SmoothlyBrokenPowerLaw) else tail.index
    index.value = fit.values["tail_index"]
    return thermal, tail


def conditional_sed_limit(templates, fit, counts, bin_index):
    """Integrate the conditional 95% posterior with a flat nonnegative K prior."""
    occupied = counts > 0
    bin_template = templates.templates[bin_index] / templates.probe_k[bin_index]
    all_source = (fit.k / templates.probe_k) @ templates.templates
    base = templates.background + all_source - fit.k[bin_index] * bin_template
    relevant = occupied & (bin_template > 0)
    scale = templates.k_scale[bin_index]
    observed = counts[relevant]
    ratio = scale * bin_template[relevant] / base[relevant]
    total = scale * bin_template.sum()
    cap = templates.max_k[bin_index] / scale

    def log_density(x):
        return float(observed @ np.log1p(x * ratio) - x * total)

    def score(x):
        return float(observed @ (ratio / (1 + x * ratio)) - total)

    if score(0) <= 0:
        mode = 0.0
    elif score(cap) >= 0:
        raise RuntimeError(f"SED bin {bin_index + 1} posterior peaks at its prior bound.")
    else:
        mode = brentq(score, 0, cap)
    peak = log_density(mode)

    def density(x):
        return np.exp(log_density(x) - peak)

    edge = min(cap, max(mode + 1.0, 2 * mode))
    while edge < cap and log_density(edge) - peak > -40:
        edge = min(cap, 2 * edge)

    def integral(lo, hi):
        return quad(density, lo, hi, epsabs=1e-9, epsrel=1e-8)[0]

    left_mass = integral(0, mode)
    total_mass = left_mass + integral(mode, edge)
    if total_mass <= 0 or not np.isfinite(total_mass):
        raise RuntimeError(f"Could not integrate the posterior in SED bin {bin_index + 1}.")
    if 0.95 * total_mass <= left_mass:
        quantile = brentq(lambda trial: integral(0, trial) - 0.95 * total_mass, 0, mode)
    else:
        quantile = brentq(
            lambda trial: left_mass + integral(mode, trial) - 0.95 * total_mass, mode, edge,
        )
    if quantile >= 0.9 * cap:
        raise RuntimeError(f"SED bin {bin_index + 1} Bayesian limit reaches its prior bound.")
    return float(quantile * scale)


def fit_broken_binned_sed(analysis, result, *, default_powerlaw=False):
    """Fit the paper SED on positive raw-background cells with fixed background."""
    thermal, tail = fitted_components(analysis, result)
    shape = thermal + tail
    edges = analysis["ei_edges"]
    pivots = np.sqrt(edges[:-1] * edges[1:])
    initial_k = np.asarray(shape.evaluate_at(pivots), dtype=float)
    sed = BinnedSED.from_response(
        analysis["prepared"]["response"],
        spectral_shape=None if default_powerlaw else shape,
        initial_fluxes=initial_k,
    )
    sed.set_units(u.keV, FLUX_UNIT)
    probe_k = np.maximum(initial_k, 1e-8)
    for parameter, probe in zip(sed.normalizations, probe_k):
        parameter.value = float(probe)
    bin_integrals = np.array([sed.integral(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
    supported = analysis["raw_background"] > 0
    scale = 1 + analysis["bg_step"] * result["hybrid_fit"].values["background_shift"]
    templates = JointSEDTemplates(
        analysis["fit_background"][supported] * scale,
        analysis["response_matrix"][supported].T * bin_integrals[:, None],
        probe_k,
        [parameter.max_value for parameter in sed.normalizations],
    )
    counts = result["counts"][supported]
    fit = templates.fit(
        counts, initial_k=initial_k, profile_ts=True, intervals=True,
        multistart_on_demand=True,
    )
    upper_profile = fit.upper95.copy()
    weak = fit.ts < 1.0
    for index in np.flatnonzero(weak):
        fit.upper95[index] = conditional_sed_limit(templates, fit, counts, index)

    conversion = KEV_TO_ERG * pivots**2
    result_frame = classify_sed_ts_only(pd.DataFrame({
        "bin_index": np.arange(1, len(edges)),
        "e_min_keV": edges[:-1], "e_max_keV": edges[1:], "e_ref_keV": pivots,
        "source_K": fit.k, "source_K_lo": fit.lower68, "source_K_hi": fit.upper68,
        "sed_erg_cm2_s": fit.k * conversion,
        "sed_lo_erg_cm2_s": fit.lower68 * conversion,
        "sed_hi_erg_cm2_s": fit.upper68 * conversion,
        "sed_ul95_erg_cm2_s": fit.upper95 * conversion,
        "sed_ul95_profile_erg_cm2_s": upper_profile * conversion,
        "ts_value": fit.ts,
    }))
    result_frame["upper_limit_method"] = np.select(
        [result_frame["plot_role"].eq("detection"), weak],
        ["detection", "conditional Bayes 95%"],
        default="profile 95%",
    )
    result_frame["restart_count"] = fit.restarted_optimizations
    return result_frame
