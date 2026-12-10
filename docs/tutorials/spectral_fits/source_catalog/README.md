# DC4 source catalog

## Analytic spectra versus catalog FITS

`DC4_Source_Catalog_Analytic_vs_FITS_Spectra_Counts.ipynb` audits the source
models against the published DC4 guide and the selected simulation definitions.
It defines the NGC 4151/1068 CPL+PL functions, Cen A and 4C+21.35 power laws,
magnetar log-parabolas, and explicitly declared Gaussian line spectra directly
in the notebook. A coverage table identifies sources whose independent analytic
parameters are not supplied; scanned/tabulated spectra are not replaced by
assumed functions.

The comparison separates literal documented amplitudes, continuous functions
normalized to `.source` Flux, the same functions sampled at the input energy
knots, and the existing catalog FITS. It then compares absolute predicted counts
with the individual source simulations, preferring the supplied LC-fixed reruns.
Separate published-amplitude curves retain the DC4 guide's galaxy fluxes and
literal continuum normalizations; they do not overwrite the selected `.source`
inputs. The notebook records the NGC coefficient differences and the approximately
threefold published/selected flux differences for LMC, M31 and Virgo.
All representations share the full three-month history, ordinary unpolarized
response and source morphology, with no target pointing cut, background or fit
to counts. This tests spectral conversion and interpolation; it does not remove
variable-source exposure or polarization mismatches. The 14 GB extended response
is projected over detector angles in bounded-memory blocks before separable
extended-source comparisons. Reusable numerical caches stay in `work/`; the
catalog and data remain unchanged. Tables and figures are saved in the notebook.

## Branches

* **`DC4-SourceCat`** contains the COSIpy model/integration changes and independent
  runtime tests. It contains no catalog analysis notebooks.
* **`SourceCatTest`** builds on it and adds the fitting, data preparation and catalog creator
  notebooks, simulation comparisons and creation-only code under `dc4_catalog_tools/`. Its `megalib.py`
  converts spatial templates during creation and is never imported during fitting.

The existing `DC4-SourceCat-TEST` branch remains unchanged as a historical reference.
`DC5-SourceCat` is unchanged too.

## Fit with the catalog

On `SourceCatTest`, run `DC4_Prepare_FullState_LC_Fixed_Mock.ipynb` once to assemble
the source-event files and supplied background. It uses `dc4_catalog.yaml`,
includes all 53 source-event files for the same 44 paper-grouped catalog entries, and writes
`DC4_ROOT/Mock_Data/SourceCatalog_LC_Fixed/dc4_full_state_lc_fixed_3months.h5`
plus its own input audit. It reuses the
same background and a shared per-file histogram cache in
`DC4_ROOT/DC4_Sources/LC_bug_fits_files/binned/`. LC-bug-fixed files are required
for the affected sources, including both MAXI sources. Selectors accept `.fits`
and `.fits.gz`, preferring an uncompressed correction when supplied; MAXI J1348
now uses `LC_bug_fits_files/MAXIJ1348_3months_unbinned_data_filtered_with_SAAcut.fits`.
Both AGN quiet/flare and low/high pairs are included.
The generator selects DC5 definitions for the nine supplied rerun files while
retaining the other DC3/DC4 sources. For the supplied MAXI J1348 rerun, the
original DC3 `.Flux` values are interpreted as means over the light-curve span;
the extra on-state duty factor is removed for this source only. No amplitudes
are fitted to simulation counts, and the original NGC 4151 injection remains selected.
The corrected MAXI J1348 input has 1,818,454 events (137,791 previously),
including 47,134 events in the saved NGC 4151 pointing selection (3,579
previously). The MAXI J1348 catalog spectrum now uses a combined mean `.Flux`
of 0.0886443301 ph cm^-2 s^-1, increasing it by 13.1945337 relative to the
previous duty-reduced spectrum. Its selected prediction is about 60,532 counts
(model/simulation 1.284); the full-observation ratio is approximately 1.155.
The remaining disagreement is not removed by adjusting the catalog to counts.

Then run `DC4_Static_Source_Catalog_Spectral_Fit.ipynb`. All analysis functions are
written directly in commented cells: no catalog/fitting helper imports and no
notebook-to-notebook execution. It uses standard COSIpy responses,
`PoissonLikelihood`, `ThreeMLPluginInterface` and threeML Minuit.
The YAML is loaded directly with astromodels' `load_model()` after changing to the
catalog directory. Keep that working directory during fitting so the relative
FITS paths resolve when loaded lazily. Other inputs and outputs use absolute paths.

An existing optional `dc4_catalog_quiescent.yaml` is migrated to the same
44-source grouping when the creator runs. Its two AGN quiet-state spectra remain
separate variant assets; the other source FITS are shared. The full-state
preparation notebook always includes both states of each AGN.

Both branches use the same external `DC4_ROOT/dc4_source_catalog/` folder:
ordinary `dc4_catalog.yaml` and **44 physical model FITS files, one per source**.
If an optional quiescent catalog already exists, creation updates it too and
retains two additional quiet-state spectra shared with that variant. Its current location is
`/Users/parshadkp/Library/CloudStorage/OneDrive-ClemsonUniversity/COSI/Radio_Quiet_AGN/DC4_Files/dc4_source_catalog`.
The files are no longer tracked or duplicated in either branch. Set `DC4_ROOT`
and `CATALOG_DIRECTORY` in the fitting notebook for another installation.
Preparation writes both observation variants and input-audit CSVs into
`DC4_ROOT/Mock_Data/SourceCatalog_LC_Fixed/` (`MOCK_DIRECTORY` in the notebooks).
The shared time-projected background cache is
`DC4_ROOT/Background/Total_DC4_BG_3months_projected_EmPhiPsiChi_with_SAAcut_withSAAbck.hdf5`.
It is the time sum of the downloaded background, not a new simulation. The
original background remains the projection input. Individual binned source-event
histograms for both preparation variants are stored in
`DC4_ROOT/DC4_Sources/LC_bug_fits_files/binned/`, including retained legacy inputs.
Their source-file/configuration hashes keep different state files distinct.
The fitting notebooks do not require this per-file cache. Detector-response and
comparison caches remain in `work/`; analysis tables and plots stay in notebook outputs.
The fit verifies their catalog/background hashes and full observation times.
Also configure the spacecraft history and detector response. Fitting needs no light
curves, `.source`, `.dat`, JSON recipe or `cosi-sim` checkout. The model folder
can be hosted elsewhere later without changing its internal relative references.

The default fit uses **all three months**, retaining existing quality cuts and
orientation livetime, with **no additional pointing or GTI cut**. NGC 4151's CPL
normalization, index (bounds -5 to +5) and cutoff are free, together with one
instrumental-background rate. All other source models are fixed. The notebook
reports the parameters and valid covariance errors, and displays the spectrum and
observed/model detector counts in the notebook. It exports no separate tables or
figures. Individual-source energy comparisons are in the creator notebook only;
the fitting notebook does not read source-event files or their per-file caches.

Large extended detector responses and reusable numerical predictions go in `work/`, outside
the model folder. The first full NSIDE-8 detector response can occupy about 14 GB.
Its cache key includes the actual selected history and response configuration.
A response from an unrelated target GTI is never silently reused.

## SciPy fit with three free nuisance sources

`DC4_Static_Source_Catalog_NGC4151_ThreeSource_BinnedSED_SciPy.ipynb` is an
independent alternative using the same full-state, full-three-month data and
static catalog. It adapts the TEST branch's true-energy BinnedSED experiment:
NGC 4151 has a free CPL normalization, index and cutoff; Crab, MAXI J1820+070,
and combined 4C+21.35 each have ten free true-energy-bin normalizations from
0.1 to 10 MeV. Each bin uses BinnedSED's default fixed power law with index -2.
The initial amplitudes preserve the original catalog photon flux integrated
over each incident-energy bin. With one free background rate, there are
34 parameters. Positions and within-bin shape parameters remain fixed.

The current catalog combines 4C+21.35's states, so this frees the combined
spectrum rather than the TEST branch's separate flare. It uses standard
COSIpy responses/folding/likelihood and threeML's SciPy L-BFGS-B directly,
without the older temporal-response helpers or a custom likelihood. Three
starts reuse the response objects and the converged start with the highest
likelihood supplies the displayed best fit. No covariance, uncertainty band,
independent SED fit, or separate report exports are calculated. The first full
catalog fold can be expensive even with the extended-response cache present.
The background lower bound is a numerical floor of one millionth of its input
rate: threeML's SciPy numerical Jacobian cannot evaluate a parameter at exactly
zero. The multistart cell applies this bound to existing likelihood objects too,
and records `ParameterOnBoundary` failures before proceeding to the next start.

## Overall-normalization comparison

`DC4_Static_Source_Catalog_NGC4151_Normalization_Sequence_SciPy.ipynb` tests
the simpler alternative of retaining the catalog spectra and freeing their
existing overall amplitudes. It compares the fixed catalog with free overall
normalizations for Crab, MAXI J1820+070, and 4C+21.35, then adds Cyg X-1,
MAXI J1348, and finally the two diffuse positron templates. The five variants
have 4, 7, 8, 9, and 11 free parameters. They use the same full three-month
observation and standard COSIpy/threeML SciPy flow. Each variant
uses multiple starts and a repeat from its best solution. Results, fitted
parameters, spectra, and projected count residuals are saved in the notebook;
no uncertainty bands or independent SED points are calculated. Executed results
show a likelihood improvement but do not recover a stable injected thermal
shape using these overall-amplitude corrections alone. The per-bin
notebook remains available as a separate experiment.

## Counts after a pointing cut

The full-state preparation notebook also saves one combined, unbinned source
input, `dc4_full_state_lc_fixed_sources_3months_unbinned.fits`, beside the existing
mock. It retains the selected source events and timestamps; background remains
separate. This export is created once and can be reused for different GTIs.

`DC4_Static_Source_Catalog_NGC4151_PointingCut_Counts.ipynb` reads that one file
and the unbinned background. It applies the identical 60-degree NGC 4151 GTI to
both inputs and the spacecraft history, then adds the selected background once.
The new mock is saved in `Mock_Data/SourceCatalog_LC_Fixed/Pointing_Cuts/`; its
matching background is saved in `Background/`. The individual source-event
FITS manifest is also included for per-source count and energy-spectrum
comparisons. Their selected histograms must sum exactly to the combined source
input; the notebook checks this before comparing with the model.

The unchanged YAML and model FITS supply the predicted counts for each catalog
source. Tables contain model counts, simulated counts, and ratios; plots show
individual spectra and the summed catalog against the selected combined data.
Responses and predictions are cached by the actual GTI/configuration under
`work/`. The native extended response is filled by standard COSIpy sky-pixel
calculations in separate workers, with resumable per-pixel checkpoints, then
opened as a read-only memory map. This changes storage/execution only. Set
`N_RESPONSE_WORKERS=1` for serial execution. For extended-source count spectra,
the completed native response is projected over detector angles once and the
standard integrated source maps are folded through that exact energy projection.
The original angular response remains available for later fitting. A first
build may be large and slow. No catalog regeneration,
light-curve input, optimizer, SED extraction, or uncertainty calculation is
involved. Change `TARGET_NAME` or `MAX_OFFAXIS`, then rerun in order to create
another selection. GTI-dependent variability is not reconstructed exactly by
the static, full-observation catalog.

## Spectral fit after the pointing cut

`DC4_Static_Source_Catalog_NGC4151_PointingCut_VariableNorm_SciPy.ipynb` fits
the full-state three-month mock with a **45-degree** NGC 4151 pointing cut,
using the same target, background, optimizer, bounds and starts as the quiescent
notebook. It prepares matching selected data/background from their combined
event inputs and reuses the GTI-specific native extended response. The full-state
YAML and both model folders remain unchanged.

The matched controls use a fixed catalog and six free overall normalizations:
Crab, 4C+21.35, MAXI J1820+070, MAXI J1348-630, PSR B1259-63 and LS 5039.
These controls keep the catalog's summed 4C quiet/flare spectrum. An additional
fit replaces 4C only in memory by two fixed spectral shapes with independent
quiet and flare amplitudes. Each component uses its own light-curve-weighted
standard point response. The other five nuisance amplitudes stay free. The
target CPL index is fixed at -1.75; its normalization and cutoff and the
instrumental-background rate are free, giving 3, 9 and 10 free parameters for
the fixed, free-summed and free-state catalog variants.

This diagnostic reads the matching DC5 4C `.source`, spectrum and light-curve
files from `cosi-sim`. It normalizes each spectrum to the original full-LC mean
Flux and weights each selected orientation interval by the exact piecewise-linear
profile average divided by the complete-LC mean. No extra duty/chunk factor or
GTI renormalization is applied. The two mean component spectra are checked
against the catalog in every native photon-energy bin. Small spectral FITS and
full detector-space state templates are cached under `work/`; no catalog assets
or per-source orientation files are written. A notebook response adapter scales
these fixed-shape templates inside the standard COSIpy/threeML Poisson flow;
the library itself is unchanged.

An optional no-catalog control is reported as unavailable if an occupied bin
has zero target/background support. The current full-state selection has one
such single-count bin, so its likelihood is not finite with the unchanged
zero-pseudocount background. The catalog fits continue with all observed bins
retained. The other 37 catalog sources remain a separate fixed sky expectation,
never rescaled by the free instrumental-background rate. Independent multistart
SciPy L-BFGS-B cells save parameter tables, best-fit spectra and projected
residuals. No covariance band or SED is calculated.

## Crab full-three-month diagnostic

`DC4_Static_Source_Catalog_Crab_Full3Months_VariableNorm_BinnedSED_SciPy.ipynb`
uses the prepared full-state three-month observation and matching background,
with no additional pointing/GTI cut. It compares Crab's catalog shape with one
free amplitude, the same fit with five variable-source amplitudes free, and a
Crab `BinnedSED` fit with ten independent true-energy amplitudes plus those
five nuisance amplitudes. Including one instrumental-background rate, these
variants have 2, 7 and 16 parameters. The binned Crab model retains the catalog
shape inside each bin and reproduces its initial photon-bin integrals exactly.
NGC 4151 remains its frozen catalog spectrum in this diagnostic.

Fits use the standard COSIpy/threeML Poisson flow and multistart SciPy L-BFGS-B.
The fixed catalog is kept separate from the instrumental background. Frozen
extended sources are contracted together through the native full-observation
response; the first missing response build is large and resumable. Model and
response caches include full-history/configuration and model-file hashes, so
NGC 4151 pointing-cut responses cannot be substituted. Best-fit spectra,
parameters, likelihood comparisons and detector-count residuals are displayed
in the notebook; no covariance bands or independent SED extraction are added.
Set `FREE_INSTRUMENTAL_BACKGROUND=False` for a control at the known injected
background rate; the variants then have 1, 6 and 15 free parameters. The mock
was assembled using the same background histogram provided to these fits.

This intentionally retains the unpolarized continuum response used in the
NGC 4151 notebook. Crab's polarized simulation can disagree in detector angles
even when its energy spectrum agrees. Flexible spectral amplitudes are a
diagnostic, not a correction for missing polarization or time-dependent
angular response.

The NGC 4151 pointing selection contains 54,915 target counts, compared with
599,435 Crab counts, 893,599 4C+21.35 counts and 25,071,036 instrumental-background
counts. Small fractional source-model discrepancies can therefore be substantial
relative to the target. The current source-only angular checks show stronger
azimuth-dependent residuals for polarized Crab/MAXI J1348 than for unpolarized
NGC 4151/4C+21.35. This motivates a polarization-response closure test; it does
not establish how much of the target's bias comes from polarization. A saved
fit result and dedicated response-closure checks are needed before assigning
the target's bias to a particular cause.

## NGC 1068 pointing-cut CPL comparison

`DC4_Static_Source_Catalog_NGC1068_PointingCut_CPL_SciPy.ipynb` defaults to a
45-degree pointing cut over the three-month full-state simulation. It selects
the same GTI from combined source events, instrumental-background events and
spacecraft history, and saves new selected mock/background products. Responses
and event histograms are cached by the actual inputs and GTI. The first native
extended-response build is large and resumable; it never substitutes a scaled
full-observation response.

Three independent multistart threeML SciPy L-BFGS-B cells fit NGC 1068 with a CPL:
no source catalog, a fixed catalog, and free overall normalizations for nearby
catalog point sources. The default 60-degree sky-neighbor radius selects Crab
(47.3 degrees away) and 3C 454.3 (58.6 degrees away), subject to nonzero response.
This sky radius differs from the 45-degree pointing limit. Source shapes and
component ratios remain fixed; no per-bin nuisance scales are introduced. The
target normalization, index and cutoff and the instrumental-background rate
are free in every variant, giving 4, 4 and 6 parameters if both neighbors
contribute. A fixed-index control is configurable. All three fits use the same
selected full mock; the no-catalog fit is not an isolated-source fit.

The notebook displays parameter values, best-fit spectra, full-model count
spectra and projected residuals. No covariance bands, parameter uncertainties
or SED points are computed. The injected target contains a nonthermal tail;
a CPL-only fit need not recover the injected thermal parameters exactly.
Static catalog averages and the unpolarized continuum response retain the
same variability/polarization limitations as the other diagnostic notebooks.
There is no background pseudocount by default; zero-support observed bins are
checked explicitly, and any optional regularization is shared by all variants.

## Separate quiescent catalog and NGC 4151 45-degree fit

`DC4_Prepare_Quiescent_LC_Fixed_Mock.ipynb` creates the self-contained folder
`DC4_ROOT/dc4_source_catalog_quiescent/`, containing
`dc4_catalog_quiescent.yaml` and 44 model FITS. It copies the current full-state
catalog and replaces only 4C+21.35's combined spectrum with its no-flare spectrum
and 3C 454.3's combined spectrum with its low-state spectrum. The other 42 FITS
are byte-for-byte copies, including corrected MAXI J1348. The ordinary YAML
format and relative asset paths are preserved. The two quiet spectra have
explicit `_quiescent.fits` filenames, making their YAML references and catalog
fingerprint distinct from the full-state catalog. The full-state products remain
unchanged. Creation uses cosi-sim; fitting does not.

The preparation overwrites
`Mock_Data/SourceCatalog_LC_Fixed/dc4_quiescent_lc_fixed_3months.h5` and its
existing input audit with the current corrected simulations. It subtracts only
the two actual flare/high-state histograms from the current full-state mock,
preserving the instrumental background exactly once. There are 44 grouped sources
and 51 retained source-event files. The retained simulations still follow their
original quiet/low light curves; they are not converted to steady three-month
on-state sources. Other variable/transient source simulations remain included.
The updated full-observation quiet mock has 13,505,277 source counts and
168,648,544 instrumental-background counts, for 182,153,821 total counts.

It also exports
`dc4_quiescent_lc_fixed_sources_3months_unbinned.fits` next to that mock. This
timestamp-preserving, source-only input is needed to construct new pointing
selections; the existing time-collapsed HDF5 histogram cannot supply a new GTI.
The FITS is explicitly marked quiescent and tied to the packaged catalog hash.

`DC4_Static_Source_Catalog_NGC4151_Quiescent_PointingCut_CPL_SciPy.ipynb`
uses that package and event input with a 45-degree NGC 4151 pointing cut. It
applies the same GTI to source events, instrumental-background events and
orientation. New selected data and background products are saved in the usual
pointing-cut and background folders. The notebook compares no catalog, a fixed
catalog, and free overall amplitudes for the six nuisance sources used in the
earlier NGC 4151 test: Crab, 4C+21.35, MAXI J1820+070, MAXI J1348-630,
PSR B1259-63 and LS 5039, subject to nonzero response. All their spectral shapes
remain fixed. NGC 4151 is CPL only, with index fixed at -1.75 by default;
normalization, cutoff and the instrumental-background rate are fitted. Set
`FIX_TARGET_INDEX=False` to fit the index. Independent multistart standard
threeML SciPy fit cells show parameter values, spectra and projected count
residuals. Covariance bands, parameter uncertainties and SED points are omitted.

## Simple spectral FITS

Each spectral file is just a `SPECTRAL_MODEL` binary table with double-precision
`ENERGY` in keV and `FLUX` in ph cm^-2 s^-1 keV^-1. These are physical source
models, not observed counts. Spectral files have no custom time, hash, provenance,
conversion-version or interpolation headers.

FITS necessarily has structural headers describing its layout. Column names and
units make the arrays interpretable; see the
[HEASARC FITS overview](https://heasarc.gsfc.nasa.gov/docs/heasarc/fits_overview.html).
Interpolation (`LINLIN` or `LOGLOG`) is a normal `SpecFromFits` property in the
YAML. `K=1` reproduces the saved spectrum; values outside its support are zero.
The interpolation rule must be retained somewhere because it changes the shape
between samples. No hidden normalization or light curve is applied.

Spatial/energy FITS retain their required HEALPix interpretation: Galactic RING,
NSIDE 8, `SKYMAP` and `ENERGIES`, differential intensity per MeV per sr. NSIDE 64
is used only internally during creation. These COSI models are not XSPEC `atable`
or OGIP PHA products. An eventual HEASARC release can add the keywords required
by its agreed product format.

Production code changes are limited to `SpecFromFits` and selective incident-energy
integration changes in `custom_functions.py`, `functions.py`, `integrals.py` and
`functions_3d.py`. Native sample integration preserves narrow features inside
broad response bins. The likelihood and `BinnedThreeMLModelFolding` are unchanged.

## Static averages and source population

The catalog follows Table 7 of the DC4 paper: **44 frozen sources, with 30 point
and 14 extended/diffuse models**. The paper's 18 prompt GRB/MGF/short-burst entries
remain excluded. It combines all four positron disk components into Disk, the
thin-disk line/continuum into Thin Disk, Cygnus 26Al/60Fe into Cygnus region, and
the three CO nova components into Nova CO. Crab's four components and both AGN
state pairs are summed into one spectrum per source. These sums preserve physical
flux/intensity; no indices are averaged. The mapping and paper labels are in
`dc4_catalog_tools/source_groups.py`.

Each source has one main component and one FITS asset: 37 spectral tables and
seven coupled spatial-energy maps. Analytic lines are finely tabulated, including
narrow features. Sources with different spatial-energy distributions, notably
Disk, are combined pixel by pixel on the union of their native energy samples.
Creation checks the old-versus-new incident-bin integrals (and every NSIDE-8
pixel for extended models) before replacing output files. It removes only
obsolete creator-owned FITS that no remaining YAML references.

After regenerating the grouped catalog, rerun full-state data preparation to
refresh source names and the catalog fingerprint. All 53 input event files and
their counts remain unchanged. Matching per-file caches are reused by their
verified hashes even when their catalog group name has changed.

For a MEGAlib file light curve, `.Flux` is a mean over the complete light-curve
span. Creation normalizes that profile to unit mean over its span, integrates over
the reference observation, then applies that average factor exactly once. Finite
profiles are zero outside their support; repeating profiles include partial cycles.
There is no chunk correction. Simulated counts never set model amplitudes.
Reference times, hashes and normalization diagnostics stay in the creator's output,
rather than model FITS headers.

Some original DC3/DC4 transient `.Flux` values are peak/on-state values. The
generator therefore uses the explicit `LC_FIXED_SOURCE_DEFINITIONS` selection
for this mixed mock: DC5 inputs for 4C+21.35 quiet/flare, 3C 454.3 low/high,
MAXI J1820, PSR B1259 and all three CO nova entries; other definitions stay
DC3/DC4. `LC_FIXED_FLUX_CONVENTIONS` explicitly marks the MAXI J1348 DC3 values
as light-curve-span means for this rerun. No extra duty factor is applied to
MAXI J1348 or to the selected DC5 mean amplitudes.
The creator displays definitions, conventions, mean fluxes and hashes in its
notebook output, not in the YAML schema or a separate CSV.

The creator's spectra comparison defaults to 12 grouped sources and controls.
It compares grouped model predictions with the sum of their actual event files.
Tables and plots stay in notebook outputs; old per-component numerical caches
remain reusable where compatible. CO nova still has a timing limitation: a
static full-observation mean misses correlations between its short flash and
pointing/occultation/livetime. Combining components into one FITS does not remove
that limitation or calibrate the catalog to the observed counts.

Static averaging discards flux/pointing correlations. The prepared observation is
a mixture of available corrected simulations and legacy inputs; it is not a newly
simulated steady sky. Both MAXI event inputs now use supplied corrections;
MAXI J1348's mean-flux interpretation is explicitly configured above. A steady/average
mock remains useful for a controlled static-catalog test. Excluded prompt events
must be absent or handled separately in matching observations.

For a flare, select matching event/background times and spacecraft history,
rebuild responses, replace the target's average spectrum and fit its interval
normalization and shape. This separation of mean models and interval analysis is
consistent with the [Fermi catalog](https://fermi.gsfc.nasa.gov/ssc/data/access/lat/8yr_catalog/)
and [LAT light-curve repository](https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/about.html).
A likelihood-derived Fermi mean need not equal a simulation-input arithmetic average.

The example is for total-intensity continuum spectroscopy, using unpolarized
copies with the continuum response. It is not a phase/state-dependent polarization
catalog. Broad incident-energy bins preserve line integrals but do not provide
narrow-line spectral resolution. Covariance bands are local Gaussian approximations;
threeML warns if physical bounds truncate their samples.
