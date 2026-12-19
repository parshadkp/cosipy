# NGC 4151 manuscript runs

Run the notebooks in their own directories with the `cosipy312` kernel and the
COSIpy package from this worktree. For batch runs with the existing kernel,
set `PYTHONPATH` to this worktree's root so it imports this checkout.

The destination is `AGN_Corona_EC_Revision1` under the paper's OneDrive parent.
The notebooks write figures under `plots/`, fit summaries under `fits/`, and
new sensitivity data and checkpoints under `data/`.

## Broken-tail revision

1. In `Fluctuate_True`, run
   `NGC4151_Paper_Plots_TH_NTH_BrokenPL_Fluctuate_True.ipynb`.
   It uses a 0.5 MeV break, a fixed lower photon index of 1, and an injected
   upper photon index of 2.8 for the two NGC 4151 thermal states. It fits
   300 Poisson trials per scan anchor over the full 0.1–10 MeV band with
   the upper photon index and tail normalization free. The output includes
   the full-band injection fraction and flux density at the 200 keV pivot
   for 50% power at the common ΔTS benchmark of 13.22. It also saves the
   24-month and 3-month fit summaries and count histograms. The 24-month
   paper figures overlay the two cutoff cases and include SED versions
   using the fitted hybrid shape and default fixed-index power-law bins.
   The SED plots hold the background fixed and retry unstable fits from
   alternate starts.
2. Run `NGC4151_Paper_Plots_Models.ipynb` from this directory. It reads the
   two 24-month broken-tail manifests to update the Case 2 panels of the
   four-panel injected spectra figure.

The broken-tail notebook is self-contained with respect to the older
Case 2 sensitivity notebooks. Its scan groups are checkpointed under
`data/Case2_Broken_PL_0p5MeV/`. If changing the exposure, response, injected
shape, trial seeds, or fit prescription, use a separate checkpoint
directory and run the corresponding simulations again.

## Other manuscript fits

Run the listed notebooks in `Sensitivity_calculator` first if regenerating
the underlying fixed-case realizations. The existing manuscript
realizations can also be read from the previous ensemble directory.
Then run the corresponding notebook in `Fluctuate_True`.

| Models | Sensitivity notebook names after `PointSource_Sensitivity_AGN_` | Fit notebook names after `NGC4151_Paper_Plots_` |
| --- | --- | --- |
| Case 1A and 1B | `Case1_ec200.ipynb`, `Case1_ec1000.ipynb` | `TH_Fluctuate_True.ipynb`, `TH_Joint_Fluctuate_True.ipynb` |
| Case 1C and 1D | `Case1_dim.ipynb`, `Case1_bright.ipynb` | `TH_Dim_Bright_Fluctuate_True.ipynb` |
| Case 3A | `Case3_ec200.ipynb` | `TH_NTH_Testagrossa_Fluctuate_True.ipynb` |

The Case 3A injection stays fixed. Its fit summary gives the likelihood
improvement relative to both the cutoff and simple power laws. The
ΔTS benchmark applies to the added-component comparison. Source-detection
and individual SED bin criteria keep their existing definitions.

For an unbroken Case 2 reference at 13.22, run
`PointSource_Sensitivity_AGN_Case2_ec200.ipynb` and
`PointSource_Sensitivity_AGN_Case2_ec1000.ipynb` first, followed by
`NGC4151_Paper_Plots_TH_NTH_Fluctuate_True.ipynb`. Its output filenames
identify the unbroken reference. NGC 1068's manuscript figures use the
separate flux-based detectability calculation.

To regenerate the NGC 1068 flux–TS inputs used by the detectability heatmaps,
run `docs/tutorials/source_injector/Point_source_flux_significance_NGC1068_Asimov.ipynb`.
It exports the energy-flux CSVs for 128 and 400 keV under `data/NGC1068_flux`.
This is a source-detection statistic for a fixed spectrum and does not use
the added-component benchmark.
