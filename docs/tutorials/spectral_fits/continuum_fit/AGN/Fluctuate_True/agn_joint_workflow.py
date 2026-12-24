"""NGC 4151 paper simulations and response-folded threeML fits."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import astropy.units as u
from astropy.io import fits as fits_io
from astromodels import Cutoff_powerlaw, Model, Parameter, PointSource, Powerlaw
from astromodels import SmoothlyBrokenPowerLaw, Super_cutoff_powerlaw
from cosipy.interfaces import ThreeMLPluginInterface
from cosipy.threeml import BinnedSED
from numba import njit
from iminuit import Minuit
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import brentq
from threeML import DataList, JointLikelihood, OGIPLike
from threeML.minimizer.minimization import FitFailed

DC4 = Path.home() / "Library/CloudStorage/OneDrive-ClemsonUniversity/COSI/Radio_Quiet_AGN/DC4_Files"
XRAY = DC4.parent / "XRay"
OUTPUT_DIR = DC4.parent / "GammaRay/Paper_Models/Fluctuate_True/Rev_1"
PLOT_DIR = DC4.parent.parents[1] / "Papers/AGN_Corona_EC_Revision1/plots"
BACKGROUND = DC4 / "Background/Total_DC4_BG_3months_binned_data_filtered_with_SAAcut_withSAAbck_NGC4151_60deg_fov_cut.hdf5"
KEV_TO_ERG = u.keV.to(u.erg)
FLUX_UNIT = u.keV**-1 * u.cm**-2 * u.s**-1

THERMAL_CASES = {
    "2A": (203., .12, -1.74),
    "2B": (1000., .12, -1.74),
    "1C": (1000., .035, -1.81),
    "1D": (264., .15, -1.71),
    "3A": (203., .12, -1.74),
}


def thermal_shape(case):
    cutoff, norm, index = THERMAL_CASES[case]
    shape = Cutoff_powerlaw(K=norm * 200**index, piv=200., index=index, xc=cutoff)
    shape.K.bounds = (1e-12, 1.)
    shape.index.bounds = (-3., 1.)
    shape.xc.bounds = (100., 10000.)
    return shape


def tail_shape(settings):
    name = settings["family"]
    index = settings.get("index", -2.8)
    if name == "turnover":
        shape = Super_cutoff_powerlaw(K=1., piv=1000., index=index, xc=settings["xc"])
        gamma = settings["gamma"]
        shape.gamma.min_value = min(shape.gamma.min_value, gamma)
        shape.gamma.value = gamma
        shape.gamma.fix = True
        shape.xc.fix = True
    elif name == "broken_powerlaw":
        shape = SmoothlyBrokenPowerLaw(K=1., pivot=200., alpha=settings.get("alpha", -1.),
                                       beta=index, break_energy=settings.get("xc", 500.),
                                       break_scale=settings.get("smoothness", .1))
        shape.alpha.fix = shape.break_energy.fix = shape.break_scale.fix = True
    elif name == "powerlaw":
        shape = Powerlaw(K=1., piv=200., index=index)
    elif name == "hadronic":
        shape = Cutoff_powerlaw(K=1., piv=200., index=index, xc=settings.get("xc",2000.))
        shape.xc.bounds = (100., 10000.)
    else:
        raise ValueError(f"Unknown tail model {name}.")
    shape.K.bounds = (1e-30, 10.)
    slope = shape.beta if name == "broken_powerlaw" else shape.index
    slope.bounds = (-5., 1.)
    slope.fix = not settings.get("fit_index", True)
    return shape


def energy_flux(shape, lower=100., upper=10000.):
    return KEV_TO_ERG * quad(lambda e: e*shape(e), lower, upper, epsabs=0., epsrel=1e-7)[0]


def normalized_tail(thermal, settings, fraction):
    tail = tail_shape(settings)
    unit = energy_flux(tail)
    scale = energy_flux(thermal)*fraction/(1-fraction)/unit
    tail.K.value = max(scale, tail.K.min_value)
    tail.K.delta = max(tail.K.value*.08, 1e-9)
    return tail


@lru_cache(maxsize=2)
def prepare(exposure):
    # Keep the on-disk background and the pointing cut paired.
    import sys
    import agn_cosi_fit_utils
    folder = Path(agn_cosi_fit_utils.__file__).resolve().parents[3] / "Sensitivity_calculator"
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    from agn_fixed_case_sensitivity import prepare_case
    from agn_cosi_fit_utils import _hist_values

    prepared = prepare_case({
        "case_tag": "NGC4151",
        "longitude_deg": 155.077, "latitude_deg": 75.063, "fov_cut_deg": 60.,
        "background_path": BACKGROUND,
        "primary": {"kind":"cpl", "K":.12, "pivot_keV":1., "cutoff_keV":203., "index":-1.74},
    }, exposure_months=exposure)
    response = prepared["fit_point_source_response"]
    assert list(response.axes.labels) == ["Ei","Em","Phi","PsiChi"]
    axes = response.axes
    edges = [axes[k].edges.to_value(unit) for k,unit in (("Ei",u.keV),("Em",u.keV),("Phi",u.deg))]
    background = _hist_values(prepared["background_expectation"]).reshape(-1)
    matrix = np.ascontiguousarray(_hist_values(response).reshape(len(edges[0])-1,-1).T)
    assert matrix.shape[0] == background.size and np.all(background >= 0)
    return dict(matrix=matrix, background=background, ei=edges[0], em=edges[1], phi=edges[2],
                nside=axes["PsiChi"].nside, scheme=axes["PsiChi"].scheme,
                exposure=exposure, response=prepared["response"])


class Quadrature:
    def __init__(self, edges, n):
        nodes, weights = leggauss(n)
        half = np.diff(edges)[:,None]/2
        energy = (edges[1:]+edges[:-1])[:,None]/2 + half*nodes
        self.energy = np.maximum(energy, np.finfo(float).tiny)
        self.weights = half*weights

    def integrate(self, shape):
        photons = shape(self.energy.ravel()).reshape(self.energy.shape)
        return np.sum(self.weights*photons, axis=1)


@njit(cache=True, fastmath=True)
def relative_poisson(matrix, background, observed, photons, scale):
    score = 0.
    for i in range(observed.size):
        expected = scale * background[i]
        for j in range(photons.size):
            expected += matrix[i, j]*photons[j]
        delta = expected-observed[i]
        if observed[i] > 0:
            score += observed[i]*np.log1p(delta/observed[i])-delta
        else:
            score -= expected
    return score


class PaperJointLikelihood(JointLikelihood):
    """Supply the response-folded likelihood gradient to threeML MINUIT."""

    def _get_minimizer(self, *args, **kwargs):
        minimizer = super()._get_minimizer(*args, **kwargs)
        original = minimizer.minuit
        if all(hasattr(plugin, "score") for plugin in self._data_list.values()):
            fast = Minuit(minimizer.function, *original.values, name=original.parameters, grad=self._gradient)
            fast.limits = list(original.limits)
            fast.errors = list(original.errors)
            fast.errordef = original.errordef
            minimizer.minuit = fast
        minimizer.minuit.strategy = 0
        minimizer.minuit.tol = .02
        return minimizer

    def _gradient(self, *points):
        parameters = list(self._free_parameters.values())
        for parameter, value in zip(parameters, points):
            parameter._set_internal_value(value)
        plugins = list(self._data_list.values())
        scores = [plugin.score() for plugin in plugins]
        shape_names = set(next(iter(self.likelihood_model.point_sources.values())).spectrum.main.shape.free_parameters)
        gradient = np.zeros(len(parameters))
        for i, (parameter,value) in enumerate(zip(parameters,points)):
            if parameter.name in shape_names:
                step = 1e-4
                parameter._set_internal_value(value+step)
                right = [plugin.integrated_photons() for plugin in plugins]
                parameter._set_internal_value(value-step)
                left = [plugin.integrated_photons() for plugin in plugins]
                parameter._set_internal_value(value)
                gradient[i] = sum(score[0] @ (r-l) for score,r,l in zip(scores,right,left))/(2*step)
            else:
                gradient[i] = sum(score[2] for score in scores if score[1] == parameter.name)
        return gradient


class COSILike(ThreeMLPluginInterface):
    """Binned COSI threeML plugin for the positive DC4 background cells.

    The point-source response comes from cosipy. Integrate the astromodels
    spectrum into incident-energy bins, then apply the fixed pointing response.
    Center the Poisson statistic at the observed counts for numerical stability.
    """

    def __init__(self, matrix, background, incident_edges):
        super().__init__("COSI", likelihood=None, response=None)
        self.matrix = matrix
        self.background = background
        self.quadrature = Quadrature(incident_edges, 64)
        self.counts = None
        self._scale = Parameter("COSI_background", 1., min_value=.001, max_value=5., delta=.01)
        self._threeml_bkg_parameters = OrderedDict([(self._scale.name,self._scale)])

    def update_nuisance_parameters(self, parameters):
        self._threeml_bkg_parameters = parameters
        self._scale = parameters["COSI_background"]

    def set_model(self, model):
        self._shape = next(iter(model.point_sources.values())).spectrum.main.shape
        self._sed_integrals = None
        if isinstance(self._shape, BinnedSED):
            initial = np.array([p.value for p in self._shape.normalizations])
            if np.any(initial <= 0):
                raise ValueError("BinnedSED needs positive initial fluxes.")
            self._sed_integrals = self.quadrature.integrate(self._shape) / initial

    def set_counts(self, counts):
        self.counts = counts

    def get_number_of_data_points(self):
        return len(self.background)

    def integrated_photons(self):
        if self._sed_integrals is not None:
            values = np.array([p.value for p in self._shape.normalizations])
            return self._sed_integrals * values
        return self.quadrature.integrate(self._shape)

    def get_log_like(self):
        return float(relative_poisson(self.matrix,self.background,self.counts,
                                      self.integrated_photons(),self._scale.value))

    def score(self):
        mean = self.matrix @ self.integrated_photons() + self._scale.value*self.background
        residual = 1 - self.counts/mean
        return residual @ self.matrix, self._scale.name, residual @ self.background


class FixedOGIPLike(OGIPLike):
    """OGIPLike's native likelihood with its active response rows cached."""

    def configure_response(self):
        response = self._response
        self.quadrature = Quadrature(response.monte_carlo_energies,4)
        self.active_response = np.ascontiguousarray(response.matrix[self._mask]*self.exposure)

    def set_model(self, model):
        super().set_model(model)
        self.shape = next(iter(model.point_sources.values())).spectrum.main.shape

    def integrated_photons(self):
        return self.quadrature.integrate(self.shape)

    def get_model(self, precalc_fluxes=None):
        photons = self.integrated_photons() if precalc_fluxes is None else precalc_fluxes
        return self._nuisance_parameter.value * (self.active_response @ photons)

    def score(self):
        source = self.active_response @ self.integrated_photons()
        scale = self._nuisance_parameter.value
        mean = scale*source
        obs = self.current_observed_counts
        if self.name == "BAT":
            residual = (mean-obs)/self.current_observed_count_errors**2
        else:
            off = self.current_background_counts
            alpha = float(self.scale_factor)
            delta = (1+alpha)*mean-alpha*(obs+off)
            radicand = delta**2 + 4*alpha*(1+alpha)*off*mean
            fitted_off = (np.sqrt(radicand)-delta)/(2*alpha*(1+alpha))
            residual = 1 - obs/(mean+alpha*fitted_off)
        return scale*(residual @ self.active_response),self._nuisance_parameter.name,residual @ source


def xray_plugins(case):
    if case in ("2A","3A"):
        pha = XRAY / "SWIFT_J1210.5+3924_resp.pha"
        response = XRAY / "swiftbat_survey_full.rsp"
    else:
        names = {"2B":"1000_gamma_1dot75", "1C":"1000_gamma_1dot81_faint", "1D":"264_gamma_1dot71"}
        pha = XRAY / "Simulations" / f"simulate_bat_ec_{names[case]}.pha"
        response = XRAY / "Simulations/BAT_157m_swiftbat_survey_full_157m.rsp"
    bat = FixedOGIPLike("BAT", observation=str(pha), response=str(response))
    bat.set_active_measurements("40-195")
    plugins = [bat]
    for module in ("A","B"):
        stem = f"nu60001111005{module}01"
        plugin = FixedOGIPLike(f"NuSTAR{module}", observation=str(XRAY/f"{stem}_sr.pha"),
                               background=str(XRAY/f"{stem}_bk.pha"), response=str(XRAY/f"{stem}_sr.rmf"),
                               arf_file=str(XRAY/f"{stem}_sr.arf"))
        plugin.set_active_measurements("40-79")
        plugins.append(plugin)
    for plugin in plugins:
        plugin.use_effective_area_correction(.2,1.8)
        plugin.configure_response()
    return plugins


@dataclass
class Fit:
    nll: float
    values: dict
    errors: dict
    results: object = None


def fit_multistart(like, starts, covariance=False):
    """Keep the lowest finite likelihood statistic from the converged starts."""
    parameters = like.likelihood_model.free_parameters
    best = last_error = None
    tried = set()

    def fit_at(values, compute_covariance):
        for name, parameter in parameters.items():
            parameter.value = float(values[name])
        estimates, stats = like.fit(quiet=True, compute_covariance=compute_covariance,
                                    n_samples=1000 if compute_covariance else 1)
        return Fit(float(stats.loc["total", "-log(likelihood)"]),
                   {name: p.value for name, p in parameters.items()},
                   estimates.to_dict(orient="index"),
                   like.results if compute_covariance else None)

    for values in starts:
        key = tuple(values[name] for name in parameters)
        if key in tried:
            continue
        tried.add(key)
        try:
            trial = fit_at(values, False)
        except (FitFailed, RuntimeError, ValueError) as error:
            last_error = error
            continue
        if np.isfinite(trial.nll) and (best is None or trial.nll < best.nll):
            best = trial
    if best is None:
        raise RuntimeError("No fit start returned a finite likelihood.") from last_error
    if covariance:
        refined = fit_at(best.values, True)
        if not np.isfinite(refined.nll) or refined.nll > best.nll + .005:
            raise RuntimeError("The covariance fit did not recover the best likelihood.")
        return refined
    return best


class JointEngine:
    def __init__(self, data, case, settings=None, start_fraction=.15, joint=True):
        self.case, self.settings, self.joint = case, settings, joint
        self.data = data
        self.mask = data["background"] > 0
        self.background = data["background"][self.mask]
        self.matrix = np.ascontiguousarray(data["matrix"][self.mask])
        self.thermal = thermal_shape(case)
        self.quadrature = Quadrature(data["ei"],64)
        self.base = self.background + self.matrix @ self.quadrature.integrate(self.thermal)
        self.tail_unit = None
        if settings is not None:
            unit_tail = normalized_tail(self.thermal,settings,.5)
            self.tail_unit = self.matrix @ self.quadrature.integrate(unit_tail)
            self.tail_norm_at_half = unit_tail.K.value
        self.xray = xray_plugins(case) if joint else []
        self.hypotheses = {}
        self.guide_starts = {}
        for kind in (("thermal","hybrid","powerlaw") if settings is not None else ("thermal","powerlaw")):
            if kind == "hybrid":
                shape = thermal_shape(case)+normalized_tail(self.thermal,settings,start_fraction)
            elif kind == "powerlaw":
                shape = Powerlaw(K=self.thermal.K.value,piv=200.,index=-1.9)
                shape.K.bounds = (1e-12,1.)
                shape.index.bounds = (-5.,1.)
            else:
                shape = thermal_shape(case)
            cosi = COSILike(self.matrix,self.background,data["ei"])
            xray = self.xray
            model = Model(PointSource("NGC4151", l=155.077, b=75.063, spectral_shape=shape))
            like = PaperJointLikelihood(model, DataList(cosi,*xray), verbose=False)
            like.set_minimizer("MINUIT")
            self.hypotheses[kind] = like,model,cosi,{k:p.value for k,p in model.free_parameters.items()}

    def counts(self, seed, fraction=0.):
        rng = np.random.default_rng(seed)
        counts = rng.poisson(self.base)
        if self.tail_unit is not None and fraction > 0.:
            # A list of uniformly marked Poisson arrivals gives common random
            # numbers across tested fractions with the correct marginals.
            odds = fraction/(1-fraction)
            tail_total = self.tail_unit.sum()
            # Generate in unit-odds blocks to limit memory at small fractions.
            probability = self.tail_unit/tail_total
            for block in range(int(np.ceil(odds))):
                n = rng.poisson(tail_total)
                mark = rng.random(n)
                cells = rng.choice(self.tail_unit.size, size=n, p=probability)
                np.add.at(counts,cells[mark < odds-block],1)
        return counts

    def fit(self, counts, kind, covariance=False, extra_starts=(), fraction=None):
        like, model, cosi, defaults = self.hypotheses[kind]
        cosi.set_counts(counts)
        cosi.set_model(model)
        for plugin in self.xray:
            plugin.set_model(model)
        prefix = "NGC4151.spectrum.main."
        if kind == "hybrid":
            tail_norm = prefix + "composite.K_2"
            injection = defaults.copy()
            if fraction is not None:
                seed_fraction = max(fraction, .001)
                injection[tail_norm] = self.tail_norm_at_half * seed_fraction/(1-seed_fraction)
            alternative = injection.copy()
            alternative[tail_norm] *= 2
            for name in (prefix+"composite.index_2", prefix+"composite.beta_2"):
                if name in alternative:
                    alternative[name] += .35
            tail_cutoff = prefix + "composite.xc_2"
            if tail_cutoff in alternative:
                alternative[tail_cutoff] *= .65
            starts = [defaults, injection, alternative]
        elif kind == "thermal":
            alternative = defaults.copy()
            alternative[prefix+"Cutoff_powerlaw.index"] -= .12
            alternative[prefix+"Cutoff_powerlaw.xc"] *= 1.5
            starts = [defaults, alternative]
        else:
            alternative = defaults.copy()
            alternative[prefix+"Powerlaw.index"] += .25
            starts = [defaults, alternative]
        if kind in self.guide_starts:
            starts.append(self.guide_starts[kind])
        starts.extend(extra_starts)
        parameters = model.free_parameters
        starts = [{name: np.clip(start.get(name, defaults[name]), p.min_value, p.max_value)
                   for name, p in parameters.items()} for start in starts]
        try:
            return fit_multistart(like, starts, covariance)
        except RuntimeError as error:
            raise RuntimeError(f"Could not fit {kind} for {self.case}.") from error

    def compare(self, counts, covariance=False, compare_powerlaw=False, *, fraction=None, previous=None):
        previous = previous or {}
        thermal_starts = (previous["thermal"].values,) if "thermal" in previous else ()
        null = self.fit(counts, "thermal", covariance, extra_starts=thermal_starts)
        results = {"thermal":null}
        if self.settings is not None:
            hybrid_starts = (previous["hybrid"].values,) if "hybrid" in previous else ()
            fit = self.fit(counts, "hybrid", covariance, extra_starts=hybrid_starts, fraction=fraction)
            if fit.nll > null.nll + .005:
                # Retry near the nested thermal solution if the hybrid fit
                # returned a worse likelihood.
                prefix = "NGC4151.spectrum.main."
                near_null = {prefix+f"composite.{name}_1": null.values[prefix+f"Cutoff_powerlaw.{name}"]
                             for name in ("K", "index", "xc")}
                near_null.update({name: value for name, value in null.values.items()
                                  if not name.startswith(prefix)})
                near_null[prefix+"composite.K_2"] = 1e-30
                fit = self.fit(counts, "hybrid", covariance, extra_starts=(*hybrid_starts, near_null),
                               fraction=fraction)
                if fit.nll > null.nll + .005:
                    raise RuntimeError(f"The hybrid fit for {self.case} is worse than its nested thermal fit.")
            results["hybrid"] = fit
            results["delta_ts"] = max(0., 2*(null.nll-fit.nll))
        if compare_powerlaw:
            powerlaw = self.fit(counts,"powerlaw",covariance)
            results["powerlaw"] = powerlaw
            results["delta_ts_vs_powerlaw"] = 2*(powerlaw.nll-results.get("hybrid",null).nll)
        if self.settings is None and covariance:
            results["delta_ts_cosi_source"] = self.cosi_source_ts(counts,null)
        return results

    def cosi_source_ts(self, counts, source_fit):
        """Compare the joint thermal fit's COSI likelihood with its background-only fit."""
        cosi = COSILike(self.matrix,self.background,self.data["ei"])
        cosi.set_counts(counts)
        cosi.set_model(source_fit.results.optimized_model)
        cosi._scale.value = source_fit.values["COSI_background"]
        source_like = cosi.get_log_like()

        source = thermal_shape(self.case)
        source.K.value = source.K.min_value
        for parameter in source.parameters.values():
            parameter.fix = True
        model = Model(PointSource("NGC4151",l=155.077,b=75.063,spectral_shape=source))
        fit = PaperJointLikelihood(model,DataList(cosi),verbose=False)
        best = fit_multistart(fit, [{"COSI_background": scale} for scale in (1., .8)])
        return max(0.,2*(best.nll+source_like))


def source_counts(engine, fraction=0.):
    source = engine.base-engine.background
    if engine.tail_unit is not None and fraction:
        source = source + engine.tail_unit * fraction/(1-fraction)
    return source


def _initialize_worker(path, case, settings, anchor, joint):
    global _worker_engine
    from threeML.io.logging import silence_console_log

    silence_console_log()
    with np.load(path) as data:
        _worker_engine = JointEngine(
            {key:data[key] for key in ("matrix","background","ei")},case,settings,anchor,joint
        )
    guide = _worker_engine.base.copy()
    if settings is not None:
        guide += _worker_engine.tail_unit * anchor/(1-anchor)
    for kind in ("thermal","hybrid") if settings is not None else ("thermal",):
        try:
            best = _worker_engine.fit(guide, kind, fraction=anchor)
            _worker_engine.guide_starts[kind] = best.values
        except RuntimeError:
            pass


def _trial(task):
    seed, fraction = task
    engine = _worker_engine
    counts = engine.counts(seed,fraction)
    row = engine.compare(counts, fraction=fraction)
    if "delta_ts" in row:
        value = row["delta_ts"]
    else:
        value = row["thermal"].values["NGC4151.spectrum.main.Cutoff_powerlaw.xc"]
    return seed, value


class ThresholdNotBracketed(RuntimeError):
    """The searched flux range did not bracket the requested median TS."""


def run_ensemble(engine, anchor, seeds, target=16., workers=6, precision=.002, fixed_fraction=None):
    """Find the first bracket reached around the Asimov starting fraction.

    At a trial flux every realization is a separate native threeML fit.
    The crossing criterion is the median joint likelihood improvement.
    The returned threshold is an evaluated point on the upper side of the
    bracket. Scan uncertainty from the finite ensemble is separate.
    """
    from tempfile import TemporaryDirectory

    seeds = np.asarray(seeds,dtype=np.int64)
    scanned = []
    cache = {}
    with TemporaryDirectory(prefix="ngc4151_joint_scan_") as folder:
        path = Path(folder)/"response.npz"
        np.savez(path,**{key:engine.data[key] for key in ("matrix","background","ei")})
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker,
                                 initargs=(path,engine.case,engine.settings,anchor,engine.joint)) as pool:

            def evaluate(f):
                f = round(float(f),7)
                if f not in cache:
                    print(f"{engine.case}: fitting {len(seeds)} realizations at f_nt={f:.3%}",flush=True)
                    matches = []
                    for i,row in enumerate(pool.map(_trial,((int(seed),f) for seed in seeds),chunksize=4),1):
                        matches.append(row)
                        if i % 50 == 0:
                            print(f"{engine.case}: {i}/{len(seeds)} complete at {f:.3%}",flush=True)
                    cache[f] = matches
                    values = np.array([v for _,v in matches])
                    point = {"fraction":f,"median":float(np.median(values)),
                             "seeds":[int(seed) for seed,_ in matches],"values":values.tolist()}
                    if engine.settings is not None:
                        point["pass_rate"] = float(np.mean(values >= target))
                    scanned.append(point)
                    print(f"{engine.case}: median = {np.median(values):.4f} at {f:.3%}",flush=True)
                return float(np.median([v for _,v in cache[f]]))

            if engine.settings is None or fixed_fraction is not None:
                fraction = 0. if fixed_fraction is None else round(fixed_fraction,7)
                evaluate(fraction)
            else:
                # Begin at the published Asimov example. Use the trial score
                # to put the second point on the other side of the threshold.
                low = high = round(anchor,7)
                low_ts = high_ts = evaluate(anchor)
                step = .025
                for _ in range(10):
                    if low_ts < target <= high_ts:
                        break
                    if high_ts < target:
                        high = round(min(.95,high+step),7)
                        high_ts = evaluate(high)
                        if high == .95 and high_ts < target:
                            raise ThresholdNotBracketed("The median TS remained below the target at f_nt=95%.")
                    else:
                        low = round(max(0.,low-step),7)
                        low_ts = evaluate(low)
                        if low == 0. and low_ts >= target:
                            raise ThresholdNotBracketed("The thermal-only injection already reaches the median TS target.")
                    step *= 1.7
                else:
                    raise ThresholdNotBracketed("Could not bracket the median TS threshold.")

                while high-low > precision and high_ts-target > .08:
                    f = low + (high-low)*(target-low_ts)/(high_ts-low_ts)
                    f = round(float(np.clip(f,low + .2*(high-low), high - .2*(high-low))),7)
                    score = evaluate(f)
                    if score < target:
                        low,low_ts = f,score
                    else:
                        high,high_ts = f,score
                fraction = high

    points = cache[fraction]
    value_median = np.median([v for _,v in points])
    seed, value = min(points,key=lambda item:abs(item[1]-value_median))
    return dict(fraction=fraction, seed=int(seed), median=value_median, representative_value=value,
                trials=len(seeds), scan=scanned)


_CASE_FOLDERS = {
    "1C": "Case1_dim",
    "1D": "Case1_bright",
    "2A": "Case2_ec200",
    "2B": "Case2_ec1000",
    "3A": "Case3_ec200",
}
_THERMAL_FOLDERS = {"2A": "Case1_ec200", "2B": "Case1_ec1000"}


def case_output_dir(root, case, *, thermal_only=False):
    """Return the case directory using the Sensitivity_Ensemble naming."""
    folder = _THERMAL_FOLDERS.get(case) if thermal_only else None
    return Path(root) / (folder or _CASE_FOLDERS[case])


def save_paper_plot(figure, stem):
    """Write the paper figure as a vector PDF."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / f"{stem}.pdf"
    figure.savefig(path, bbox_inches="tight")
    return path


def save_products(engine, family, scan, counts, result, output_dir):
    """Write the representative FITS count cube and the corresponding fit summary."""
    import json

    output_dir = case_output_dir(output_dir, engine.case, thermal_only=engine.settings is None)
    output_dir.mkdir(parents=True,exist_ok=True)
    data, fraction, seed = engine.data, scan["fraction"], scan["seed"]
    stem = f"NGC4151_{family}_{engine.case}_{data['exposure']:g}months"
    dimensions = (len(data["em"])-1,len(data["phi"])-1,12*data["nside"]**2)
    cube = np.zeros(engine.mask.size,dtype=np.int32)
    cube[engine.mask] = counts
    primary = fits_io.PrimaryHDU()
    primary.header["SOURCE"] = "NGC 4151"
    primary.header["EXPMON"] = data["exposure"]
    primary.header["FOVDEG"] = 60.
    primary.header["FNT"] = fraction
    primary.header["SEED"] = seed
    primary.header["NSIDE"] = data["nside"]
    primary.header["ORDERING"] = data["scheme"]
    primary.header["CTYPE1"] = "PsiChi"
    primary.header["CTYPE2"] = "Phi"
    primary.header["CTYPE3"] = "Em"
    primary.header["MODEL"] = family
    count_file = output_dir/(stem+".fits")
    fits_io.HDUList([
        primary,
        fits_io.CompImageHDU(cube.reshape(dimensions),name="COUNTS"),
        fits_io.CompImageHDU(engine.mask.astype(np.uint8).reshape(dimensions),name="FIT_MASK"),
        fits_io.BinTableHDU.from_columns([fits_io.Column(name="EDGE",format="D",unit="keV",array=data["em"])],name="EM_EDGES"),
        fits_io.BinTableHDU.from_columns([fits_io.Column(name="EDGE",format="D",unit="deg",array=data["phi"])],name="PHI_EDGES"),
    ]).writeto(count_file,overwrite=True,checksum=True)

    info = [
        f"{stem}, original 60 degree DC4 background, positive-background cells only",
        f"Representative seed {seed}, {scan['trials']} Poisson realizations per scan point.",
        f"Injected f_nt (0.1–10 MeV energy flux) = {fraction:.8f}",
        f"Included COSI cells: {engine.mask.sum()} of {engine.mask.size}",
        f"Median {'joint delta_TS' if engine.settings else 'fitted thermal cutoff (keV)'} = {scan['median']:.8f}",
        f"Tail configuration: {engine.settings}",
    ]
    if engine.settings:
        injected = normalized_tail(engine.thermal,engine.settings,fraction)
        for low,high in ((100.,10000.),(100.,500.),(100.,1000.),(1000.,10000.)):
            info.append(f"Injected tail energy flux {low/1000:g}–{high/1000:g} MeV: {energy_flux(injected,low,high):.8g} erg cm^-2 s^-1")
    for kind,value in result.items():
        if not isinstance(value,Fit):
            info.append(f"{kind} = {value:.8f}")
        else:
            info.extend(("",f"{kind}: -log likelihood = {value.nll:.8f}"))
            for name,par in value.values.items():
                errors = value.errors.get(name,{})
                lower = errors.get("negative_error",np.nan)
                upper = errors.get("positive_error",np.nan)
                info.append(f"{name} = {par:.9g}  68% errors {lower:+.4g} {upper:+.4g}")
    (output_dir/(stem+".txt")).write_text("\n".join(info)+"\n")
    (output_dir/(stem+"_scan.json")).write_text(json.dumps(scan,indent=2))
    return count_file


def cosi_sed(engine, counts, joint_fit):
    """Fit simultaneous COSI true-energy bins with fixed fitted background."""
    shape = deepcopy(joint_fit.results.optimized_model.NGC4151.spectrum.main.shape)
    edges = engine.data["ei"]
    pivots = np.sqrt(edges[:-1]*edges[1:])
    binned = BinnedSED.from_response(engine.data["response"],spectral_shape=shape,
                                    initial_fluxes=shape(pivots))
    model = Model(PointSource("NGC4151", l=155.077,b=75.063,spectral_shape=binned))
    cosi = COSILike(engine.matrix,engine.background,edges)
    cosi.set_counts(counts)
    like = PaperJointLikelihood(model,DataList(cosi),verbose=False)
    cosi._scale.value = joint_fit.values["COSI_background"]
    cosi._scale.fix = True
    for parameter in binned.normalizations:
        parameter.delta = max(parameter.value*.08,1e-10)
    normalizations = list(binned.normalizations)
    initial = {p.path: p.value for p in normalizations}
    lower = {p.path: max(p.min_value, .5*p.value) for p in normalizations}
    fit = fit_multistart(like, (initial, lower))
    minimum = fit.nll
    values = [fit.values[p.path] for p in normalizations]

    def score(parameter, value):
        parameter.value = value
        parameter.fix = True
        try:
            profiled = fit_multistart(like, (fit.values, initial, lower))
            return max(0., 2*(profiled.nll-minimum))
        finally:
            parameter.fix = False

    rows = []
    for i,(p,v,ref) in enumerate(zip(normalizations,values,pivots)):
        bottom = p.min_value
        ts = score(p,bottom)
        upper = min(p.max_value,max(v*2,v+max(p.delta,1e-10)))
        goal = 1. if ts>4 else 2.71
        while score(p,upper)<goal and upper < p.max_value:
            upper = min(p.max_value,2*upper)
        hi = brentq(lambda value:score(p,value)-goal,v,upper,xtol=max(1e-18,v*1e-5))
        lo = brentq(lambda value:score(p,value)-1.,bottom,v,xtol=max(1e-18,v*1e-5)) if ts>4 else bottom
        conv = KEV_TO_ERG*ref**2
        rows.append((edges[i]/1000,edges[i+1]/1000,ref/1000,v*conv,lo*conv,hi*conv,ts))
    return np.array(rows)


def spectrum_band(fit, energy):
    """Pointwise 68% interval from the native threeML fit covariance."""
    model = fit.results.optimized_model
    shape = model.NGC4151.spectrum.main.shape
    best = shape(energy)
    params = shape.free_parameters
    try:
        samples = [np.asarray(fit.results.get_variates(p.path).samples) for p in params.values()]
    except (KeyError, AttributeError):
        return best, None
    if not samples or min(map(len,samples)) < 10:
        return best,None
    spectra = []
    for step in zip(*(sample[:500] for sample in samples)):
        if any((p.min_value is not None and v<p.min_value) or
               (p.max_value is not None and v>p.max_value) for p,v in zip(params.values(),step)):
            continue
        for p,v in zip(params.values(),step):
            p.value = v
        spectra.append(shape(energy))
    return best,np.quantile(spectra,[.16,.84],axis=0) if len(spectra)>=10 else None


def show_axis_frame(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)


def plot_spectra(cases, exposure, with_sed=False):
    import matplotlib.pyplot as plt

    energy = np.geomspace(100,10000,300)
    conv = KEV_TO_ERG*energy**2
    fig,ax = plt.subplots(figsize=(8,5.7),layout="constrained")
    for i,(label,record) in enumerate(cases.items()):
        engine,scan,fit_result,sed = record
        thermal = engine.thermal
        fraction = scan["fraction"]
        injected = (thermal+normalized_tail(thermal,engine.settings,fraction)) if engine.settings else thermal
        fit = fit_result.get("hybrid",fit_result["thermal"])
        best,interval = spectrum_band(fit,energy)
        color = ("tab:red","tab:blue")[i%2]
        ax.plot(energy/1000,injected(energy)*conv,ls=":",lw=2,label=f"Injected ({label})",color=color)
        ax.plot(energy/1000,best*conv,label="Best fit & 68% band" if interval is not None else "Best fit",
                lw=1.6,color=color)
        if interval is not None:
            ax.fill_between(energy/1000,interval[0]*conv,interval[1]*conv,color=color,alpha=.15)
        if with_sed and sed is not None:
            shown = sed[:,6]>4
            for selection,limit in ((shown,False),(~shown,True)):
                lo,hi,pivot,value,lower,upper,_ = sed[selection].T
                center = upper if limit else value
                error = .45*upper if limit else np.maximum(0,np.array([value-lower,upper-value]))
                ax.errorbar(pivot,center,xerr=[pivot-lo,hi-pivot],yerr=error,uplims=limit,color=color,
                            fmt="v" if limit else "o",mfc="white",capsize=3)
    handles,labels = ax.get_legend_handles_labels()
    if with_sed:
        handles.append(plt.Line2D([],[],color=".2",marker="o",mfc="white",ls="None"))
        labels.append("COSI SED")
    ax.set(xscale="log",yscale="log",xlim=(.09,11),xlabel="Energy (MeV)",
           ylabel=r"$E^2\,dN/dE$ (erg cm$^{-2}$ s$^{-1}$)")
    ax.set_title(f"NGC 4151 • {exposure:g} months")
    show_axis_frame(ax)
    ax.tick_params(which="both",direction="in",top=True,right=True)
    ax.legend(handles,labels,frameon=False)
    return fig
