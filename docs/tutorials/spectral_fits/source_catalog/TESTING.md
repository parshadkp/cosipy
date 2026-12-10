# SourceCatTest

This branch adds the creation, comparison and self-contained fitting notebooks to
`DC4-SourceCat`. Runtime COSIpy changes are inherited;
the analysis notebooks exist only here.

Open `DC4_Static_Source_Catalog_Creator.ipynb` and set `SOURCE_LIBRARY`, `DC4_ROOT`
and `ORIENTATION`. The current generator follows Table 7 of the DC4 paper and
writes 44 frozen source entries (30 point, 14 extended/diffuse), with exactly
one FITS per source. The paper's 18 prompt burst/GRB/MGF entries stay excluded.
The shared external model folder is unchanged; no runtime helper is needed by
`load_model()` or fitting.

The grouping combines the positron 26Al/44Ti line/continuum maps into Disk,
the thin-disk pair into Thin Disk, the Cygnus isotope lines into Cygnus region,
and the three CO nova components into Nova CO. Crab's four spectra are summed;
AGN state pairs remain combined. `source_groups.py` defines all 44 entries in
paper order. `simulation_files.py` assigns the same 53 event files to those
entries, with no duplication or discarded photons.

Creation first builds the original component models in a temporary directory,
then packs each group. It preserves native spectral samples and refines mixed
or analytic spectra; Gaussian lines retain fine samples. For spatial-energy
maps it sums physical intensities on the union of all energy knots. Before
installation, each packed source is checked against the sum of its original
incident-bin fluxes, including every NSIDE-8 image pixel for extended sources.

Validation from the existing 51-entry baseline produced 44 models and 44 FITS,
with maximum relative source/pixel incident-bin discrepancy 4.22e-8. Standard
notebook structure and code syntax checks pass. The full creator/migration test also passed in a temporary copy: 44 FITS,
44 single-component sources, standard `load_model()` loading and unchanged event
mapping. The two orphaned legacy quiet-state files were cleaned when their YAML
was absent. No shared observation or catalog has been overwritten during this
code update, and no fit has been run.

If an optional quiescent YAML is present, creation migrates it too; it shares
42 FITS with the full catalog and retains two different AGN spectral files.
The optional-variant migration also passed: 44 references per catalog, 42
shared models and two variant-specific AGN spectra, with unrelated files kept.
The actual creator portability/grouping/normalization cells, preparation file
selection and SciPy model setup all passed against the temporary products.
Obsolete component FITS are removed only when no remaining catalog refers to
them. Unrelated files are not deleted. Normal astromodels YAML and the simple
SPECTRAL_MODEL or SKYMAP/ENERGIES FITS layout remain unchanged.

Run the creator, then `DC4_Prepare_FullState_LC_Fixed_Mock.ipynb`, then a fitting
notebook. Preparation uses all 53 original source files plus the existing
background; only source grouping and the catalog fingerprint change. Its
full-state observation remains under `Mock_Data/SourceCatalog_LC_Fixed/`.
Per-input histograms remain in `DC4_Sources/LC_bug_fits_files/binned/`; lookup by
verified file/configuration hash allows old component-named caches to be reused.
No events are drawn or rescaled. Corrected LC files are required for the affected
sources, including MAXI J1348. Both `.fits` and `.fits.gz` corrections are accepted.

Both fitting notebooks load the ordinary YAML directly and retain the same
full three-month exposure and no additional target GTI. Their source-count checks
now expect 44 entries. Regenerate the preparation metadata after changing the
catalog, then restart fitting from model setup. Old output cells were cleared
because their source population and catalog fingerprints are obsolete.

The SciPy notebook still uses 34 free parameters: NGC 4151's three CPL parameters,
ten BinnedSED amplitudes each for Crab/MAXI J1820/4C+21.35, and one background
rate. Its within-bin indices remain fixed at -2, with initial photon-bin fluxes
matched to the catalog. The other 40 source entries stay fixed. No covariance,
uncertainty band, HESSE or independent SED fit was added.

The creator compares 12 grouped source spectra and count totals to actual
simulations in the response's native ten measured-energy bins. The grouping is
linear and does not correct the pre-existing common response bias or variable
sources' flux/exposure correlations. Original NGC 4151 input and all selected
DC3/DC4/DC5 flux conventions are retained; no amplitude is fitted to event counts.
Source-catalog unit test files remain removed at the user's request; validation
scripts and scratch model products used for this update live only under /tmp.

The SciPy background rate now has a numerical lower bound of one millionth of
its input rate. The previous zero lower bound let L-BFGS-B evaluate the gradient
at zero, raising `ParameterOnBoundary` for parameter 18 (`bkg_norm`). This failure
was reproduced through the installed threeML minimizer factory in a 19-parameter
regression; the positive-floor case converged. The actual notebook setup also
verified the parameter ordering and repair of an existing likelihood without
rebuilding responses. Boundary failures are recorded per start and do not stop
the remaining starts. The full scientific fit was not rerun for this fix.

## Corrected MAXI J1348 event replacement

The full-state mock and combined source-event FITS were rebuilt using
`LC_bug_fits_files/MAXIJ1348_3months_unbinned_data_filtered_with_SAAcut.fits`.
This replaces 137,791 legacy events with 1,818,454 corrected events. The full
mock now contains 183,865,480 counts, including the unchanged 168,648,544-count
instrumental background. Every detector-bin change was verified to equal the
new MAXI histogram minus its legacy histogram; all catalog YAML/FITS hashes
were verified unchanged.

The 60-degree NGC 4151 mock was also rebuilt with the same GTI (668 intervals,
980,415 live seconds). MAXI contributes 47,134 selected counts instead of 3,579;
the selected mock now contains 26,898,859 counts. Its background is unchanged
in every detector bin, and individually selected source files reproduce the
combined selected source histogram exactly. Previous fitted results were
cleared; no new spectral fit was performed for this event replacement.

Immediately after the event replacement, the old duty-reduced catalog predicted
about 4,588 selected MAXI J1348 counts (model/simulation 0.0973). The mean-flux
interpretation was subsequently updated as described below.

## MAXI J1348 mean-flux interpretation

For this corrected rerun, `LC_FIXED_FLUX_CONVENTIONS['maxi_j1348']` is explicitly
`mean`: the original DC3 `.Flux` values, 0.08633295828868433 and
0.0023113717669982913 ph cm^-2 s^-1, are treated as means over the LC span.
The extra 0.0757889612 duty factor is removed for MAXI J1348 only. The combined
mean flux is 0.08864433005568262 ph cm^-2 s^-1.

Only `dc4_source_catalog/maxi_j1348.fits` was regenerated from the original two
tabulated spectra using the creator's normalization and packing routines.
Its energy samples are identical, and every flux value and all ten native
incident-energy-bin integrals increase by 13.194533662371805. The packed model
also agrees with the sum of the two independently normalized components.
The YAML and all other catalog assets are byte-for-byte unchanged; all 44
sources remain frozen. The mock events, background, GTI, response configuration,
and fit settings are unchanged. The prediction cache includes the model FITS
hash, so MAXI's old expectation cannot be reused for the updated model.

The new selected prediction is approximately 60,532 counts, versus 47,134
simulated counts (ratio 1.284). The full-observation ratio inferred by linear
rescaling of the saved full-observation prediction is approximately 1.155.
These are model predictions, not counts-derived catalog adjustments. No new
spectral fit was performed for this normalization change.
