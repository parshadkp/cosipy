# DC4 source catalog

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
`DC4_ROOT/DC4_Sources/LC_bug_fits_files/binned/`. LC-bug-fixed files are preferred;
MAXI J1348's legacy simulation is
retained with a warning. Both AGN quiet/flare and low/high pairs are included.
The generator selects DC5 definitions for the nine supplied rerun files while
retaining the other DC3/DC4 sources. MAXI J1348's original on-state amplitude is
converted to a mean with its original 0/1 light curve. No amplitudes are fitted
to simulation counts, and the original NGC 4151 injection remains selected.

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
the saved three-month, 60-degree NGC 4151 selection and its matching background.
Run the pointing-counts notebook first to prepare these products and the native
extended response. The fitting notebook compares a fixed-catalog baseline with
one free overall normalization each for Crab, 4C+21.35, MAXI J1820+070,
MAXI J1348-630, PSR B1259-63, and LS 5039. Their catalog spectral shapes and
component ratios stay fixed. NGC 4151 has a free CPL normalization, index
(-5 to +5), and cutoff, plus one free instrumental-background rate: four free
parameters in the baseline and ten in the second fit. MAXI J1348 retains the
legacy-simulation warning.

Both variants use the full native `(Em, Phi, PsiChi)` Poisson likelihood through
standard COSIpy and threeML SciPy L-BFGS-B, with multiple starts. The remaining
37 sources are folded once into a separate, fixed detector-space sky component;
changing the instrumental-background rate never rescales those sky counts.
The fixed extended maps are contracted together through the native response in
small sky blocks, with checks against existing native and energy-projected
predictions. Their full angular expectations are retained for fitting. Numerical
caches are reused; parameter tables, trial results, spectra and projected count
residuals are saved in the notebook. No covariance band or SED is calculated.
The saved run gains `2 Δlog L = 57.94` with six extra amplitudes, but NGC 4151's
index reaches +5 and three nuisance amplitudes also reach bounds. Overall
normalizations alone therefore do not recover a well-constrained target shape.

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
DC3/DC4. `LC_FIXED_FLUX_CONVENTIONS` marks only the retained MAXI J1348 input
as on-state. Selected DC5 mean amplitudes are not duty-scaled a second time.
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
simulated steady sky. In particular, MAXI J1348 is still uncorrected. A steady/average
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
