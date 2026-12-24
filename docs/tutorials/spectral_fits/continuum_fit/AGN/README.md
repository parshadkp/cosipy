# NGC 4151 manuscript runs

Run each notebook in its own directory with the cosipy312 kernel and COSIpy
from this worktree. Set PYTHONPATH to the worktree root for batch runs.

The Fluctuate_True notebooks generate the COSI counts and fit them in the same
notebook. The joint fits use the original 60° DC4 background without smoothing,
retain positive-background cells, and keep the BAT and NuSTAR data fixed. The
global fits use threeML JointLikelihood with the masked COSI plugin and OGIPLike.
The SEDs use COSI data and the joint fit supplies the spectral curves.

The counts FITS files, matching fit summaries, and ensemble scan records are
written under
COSI/Radio_Quiet_AGN/GammaRay/Paper_Models/Fluctuate_True/Rev_1
in the OneDrive data folder. Outputs are grouped under case directories named
like those in Sensitivity_Ensemble. Each case folder contains its matching FITS,
fit summaries, and scan records. The FITS mask identifies the cells used in the
model comparison. The scan records contain trial identifiers and likelihood statistics.

The notebooks export PDF figures to the manuscript's plots folder in
AGN_Corona_EC_Revision1.

## Notebook runs

| Model | Notebook filename after NGC4151_Paper_Plots_ |
| --- | --- |
| 2A and 2B, smooth turnover | TH_NTH_Turnover_Joint_Fluctuate_True.ipynb |
| Thermal cutoff states | TH_Fluctuate_True.ipynb and TH_Joint_Fluctuate_True.ipynb |
| 1C and 1D, dim and bright | TH_Dim_Bright_Fluctuate_True.ipynb |
| 2A and 2B, unbroken power law | TH_NTH_Fluctuate_True.ipynb |
| 2A and 2B, broken power law | TH_NTH_BrokenPL_Fluctuate_True.ipynb |
| 3A, hadronic | TH_NTH_Testagrossa_Fluctuate_True.ipynb |

The smooth turnover uses 0.8 MeV and an exponent of −3, with the saved
Asimov thresholds as scan starting points. The scan uses 300 Poisson
realizations per tested normalization and brackets a median joint ΔTS of 16.
The hadronic injection keeps its original normalization and the summary
reports its improvement over the single cutoff and simple power laws.

After the turnover notebook, run NGC4151_Paper_Plots_Models.ipynb here to
load the 24-month injection fractions for the Case 2 spectra. The separate
Asimov scan and detectability map stay deterministic and use the same
background and joint fitting workflow.

NGC 1068 uses the separate flux-based detectability calculation in
docs/tutorials/source_injector/Point_source_flux_significance_NGC1068_Asimov.ipynb.
Its scan tables go to Rev_1/NGC1068_flux.
