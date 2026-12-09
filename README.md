# SMILE-UHURA evaluation pipeline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25017591.svg)](https://doi.org/10.5281/zenodo.25017591)

`smile-uhura` is a general-purpose toolkit for evaluating and benchmarking 3D segmentations of
vessels and other tubular structures (cerebral or retinal vasculature in volumetric scans,
coronary arteries, airways, neurons and so on). It is not tied to any dataset, modality or
challenge: you describe your own data in a short YAML file, listing one folder of reference
segmentations and one folder of predictions per method, for as many methods and datasets as
you like, and it produces

- per-case values of 28 metrics, covering voxel overlap, boundary agreement, centreline
  agreement, calibre-stratified (vessel width) recall, branch detection and topology;
- a rank-based statistical comparison of the methods: Friedman test with Kendall's *W*,
  Conover-Friedman post hoc tests with Holm correction, critical difference diagrams, Wilcoxon
  signed-rank tests against baseline methods, metric redundancy and ranking agreement
  analyses, and, if you have them, correlation with expert ratings;
- summary tables as CSV and as drop-in LaTeX, box plots per dataset, and a consolidated
  benchmark ranking.

Using it on your own data takes three steps:

```bash
pip install -e .                                  # from a clone of this repository
cp configs/example.yaml my_config.yaml            # then set gt_dir and pred_root
smile-uhura run --config my_config.yaml           # results in ./smile_uhura_outputs
```

The toolkit was developed for the
[SMILE-UHURA challenge](https://smile-uhura.github.io/) (small vessel segmentation at
mesoscopic scale from 7T MR angiograms, ISBI 2023) and is the code behind every quantitative
result in the SMILE-UHURA paper. The paper's results can be regenerated with one command; see
[Reproducing the paper](#reproducing-the-paper).

**Scope.** Inputs are 3D binary masks in NIfTI format (`.nii` or `.nii.gz`); any voxel above
zero is foreground. Distances, radii and patch sizes are measured in voxels, and the default
calibre bins and topology patch size were chosen for vessels a few voxels wide (see
[Notes and limitations](#notes-and-limitations)). 2D images, multi-class label maps and other
file formats would need converting first.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Data layout](#data-layout)
- [Configuration](#configuration)
- [Commands](#commands)
- [Outputs](#outputs)
- [Metrics](#metrics)
- [Statistical analysis](#statistical-analysis)
- [Reproducing the paper](#reproducing-the-paper)
- [Testing](#testing)
- [Notes and limitations](#notes-and-limitations)
- [Citation](#citation)
- [Licence](#licence)

## Installation

Python 3.10 or newer is required. The package runs on Linux, macOS and Windows.

With `pip`:

```bash
git clone https://github.com/SMILE-UHURA/SMILE-UHURA.git
cd SMILE-UHURA
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/SMILE-UHURA/SMILE-UHURA.git
cd SMILE-UHURA
uv venv
uv pip install -e ".[dev]"
```

This installs the `smile-uhura` command. The same commands are available as
`python -m smile_uhura.cli`. The `[dev]` extra only adds `pytest`.

## Quick start

1. Copy [`configs/example.yaml`](configs/example.yaml) and edit the paths:

   ```yaml
   out_dir: ./smile_uhura_outputs
   metric_set: consolidated
   baselines: []
   datasets:
     - name: MyDataset
       gt_dir: ./ground_truth       # one NIfTI file per case
       pred_root: ./predictions     # one sub-folder per method
       method_map: {}               # {} = every sub-folder, named after itself
   ```

2. Run the whole pipeline:

   ```bash
   smile-uhura run --config my_config.yaml
   ```

3. Look in `smile_uhura_outputs/`: the per-case metrics are in `metrics_percase.csv`, the
   tables in `tables/`, the figures in `plots/` and the overall ranking in
   `consolidated_ranking.csv`.

## Data layout

Each dataset is described by two folders.

```
ground_truth/
    case01.nii.gz
    case02.nii.gz
predictions/
    MethodA/
        case01.nii.gz
        case02.nii.gz
    MethodB/
        case01.nii.gz
        case02.nii.gz
```

- Case IDs are the file names without `.nii` or `.nii.gz`. A prediction is matched to its
  reference by case ID; it may sit directly in the method folder or in any sub-folder of it.
- Every image is binarised as *voxel value > 0*, so label maps, probability maps thresholded
  upstream and 0/1 masks are all accepted.
- A prediction must have the same grid (shape) as its reference. Missing predictions and
  shape mismatches are skipped and listed in `skipped.json`, never silently scored.
- Several datasets (for example an in-distribution and an out-of-distribution test set) can
  be listed in one config. Each is evaluated separately and also pooled; case IDs may repeat
  across datasets, since cases are always keyed by dataset and case ID together.

## Configuration

All settings live in one YAML file. Relative paths are resolved against the folder of that
file, and environment variables such as `${SMILE_UHURA_DATA}` are expanded.

| Key | Default | Meaning |
|---|---|---|
| `out_dir` | `smile_uhura_outputs` | Folder for all outputs. |
| `metric_set` | `consolidated` | Metrics analysed by `stats`, `rank` and `run` (see [Metric sets](#metric-sets)). The `--metric-set` option overrides it. |
| `datasets` | | List of datasets, each with `name`, `gt_dir`, `pred_root`, and optionally `method_map` and `case_insensitive_aliasing`. |
| `datasets[].method_map` | `{}` | Maps method folder names to display names. If given, only the listed folders are evaluated, and a listed folder that does not exist is an error. Two folders may map to the same display name. |
| `datasets[].case_insensitive_aliasing` | `true` | Treats display names that differ only in letter case (such as `LSGroup` and `LSgroup`) as one method. |
| `baselines` | `[]` | Display names of reference methods. Each gets a Wilcoxon table, and the better of them (by median) is drawn as a red dashed line in the box plots. |
| `alpha` | `0.05` | Significance level for the post hoc, Wilcoxon and expert-correlation tests. |
| `n_bootstrap` | `2000` | Bootstrap resamples for the ranking-agreement intervals. |
| `random_seed` | `0` | Seed of the bootstrap. |
| `method_order` | baselines, then alphabetical | Order of the methods in the box plots. |
| `expert_ratings` | none | Optional CSV of expert ratings, either per-method medians (`Dataset`, `Method`, one numeric column per criterion) or individual ratings (`Dataset`, `Volume`, `Method`, `Rater`, one column per criterion). Enables the expert-correlation analysis (see [Statistical analysis](#statistical-analysis)). |
| `expert_rating_gate` | `{}` | Optional rule tying one rating criterion to another, for individual ratings: `{Q1: Q2}` counts a rater's Q1 as 0 wherever that rater gave Q2 = 0. |
| `percase_csv` | `out_dir/metrics_percase.csv` | Analyse an existing per-case metrics table instead, for example the one in `paper_results/`. |
| `plot_style` | | `dpi`, `font_size`, `figsize_cd`, `figsize_bar`, `figsize_heatmap`, `figsize_box`, `palette`, `box_palette`, `style` (a Matplotlib style), and `box_limits`, a mapping from metric to an axis cap: for each listed metric an additional "limited" box plot is drawn, so that a few extreme methods do not hide the differences between the rest. |

## Commands

```bash
smile-uhura run     --config CONFIG [--metric-set SET] [--out DIR]   # metrics, then statistics, tables and figures
smile-uhura metrics --config CONFIG [--out DIR]                      # per-case metrics only
smile-uhura stats   --config CONFIG [--metric-set SET] [--out DIR]   # statistics, tables and figures from an existing metrics table
smile-uhura rank    --config CONFIG [--metric-set SET] [--out DIR]   # print the consolidated ranking
```

The metric computation is resumable: rows already present in `metrics_percase.csv` are
skipped, so an interrupted run can simply be restarted, and adding a new method or case only
computes the new rows. To recompute everything, delete or move the CSV first. Statistics can
be rerun for any metric set without recomputing metrics, because every metric is always
computed.

The pipeline can also be used from Python:

```python
from smile_uhura.config import load_config
from smile_uhura.pipeline import run_all

cfg = load_config("my_config.yaml")
results = run_all(cfg)
print(results["ranking"])
```

The metric engine on its own scores one prediction against one reference:

```python
from smile_uhura.io import read_mask
from smile_uhura.metrics.core import Reference, score

gt, _ = read_mask("ground_truth/case01.nii.gz")
pred, _ = read_mask("predictions/MethodA/case01.nii.gz")
values = score(Reference(gt), pred)      # dict of all metrics
```

A `Reference` precomputes everything that depends only on the reference (skeleton, branches,
surface, patch topology), so scoring many methods against the same case is fast.

## Outputs

| File | Content |
|---|---|
| `metrics_percase.csv` | One row per dataset, case and method, with every metric and the counts behind it (TP/FP/FN/TN, skeleton and surface sizes, number of branches and patches). |
| `skipped.json` | Case-method pairs that could not be scored, with the reason. |
| `metric_discriminative_power.csv` | Per metric: Friedman chi-squared and *p*, Kendall's *W*, number of significantly different method pairs, best and worst method, spread of medians. |
| `method_average_ranks.csv` | Mean rank of every method on every metric (1 = best). |
| `within_case_rank_correlation.csv` | Spearman correlation between the within-case method rankings of every pair of metrics. |
| `complementarity_vs_Dice.csv` | Kendall's tau (with bootstrap 95% interval) between each metric's method ranking and that of Dice, plus the within-case correlation. |
| `consolidated_ranking.csv` | Mean rank per metric and their average (`MeanRank`), methods sorted best first. |
| `run_info.json` | Metric set, baselines, alpha, numbers of cases and methods. |
| `tables/per_method_median_iqr_<scope>.csv`, `tables/per_method_mean_sd_<scope>.csv` | Per-method summaries for each dataset and for all cases (`AllCases`). |
| `tables/conover_pvalues_<metric>.csv` | Holm-adjusted Conover-Friedman *p*-value matrix. |
| `tables/wilcoxon_vs_<baseline>.csv` | Wilcoxon signed-rank test of every method against a baseline, with median difference, direction, raw and Holm-adjusted *p*. |
| `tables/metric_expert_correlation.csv`, `tables/expert_ratings_median.csv` | Correlation of metrics with expert ratings, and the median ratings it used (only with `expert_ratings`). With individual ratings, also `*_all_rated.csv` for every fully rated volume. |
| `tables/tex/*.tex` | LaTeX versions: median and IQR tables per scope, the discriminative-power table and the expert-correlation table. They need the `booktabs` package. |
| `plots/cd_<metric>.pdf/.png` | Critical difference diagrams. |
| `plots/metric_discriminative_power.pdf/.png` | Kendall's *W* of every metric, coloured by family, annotated with the number of significant pairs. |
| `plots/metric_rank_correlation.pdf/.png` | Redundancy heatmap. |
| `plots/box/<scope>_box_<metric>.pdf/.png` | Box plot per metric for each dataset and for all cases, with the better baseline's median as a red dashed line. `<scope>_limited_box_<metric>` is the capped version for metrics in `box_limits`. |

## Metrics

All distances and radii are in voxels. The foreground of every image is *value > 0*;
connected components use 26-connectivity for the foreground.

### Challenge metrics

These are the five metrics announced in the challenge protocol. They follow the
EvaluateSegmentation tool of Taha and Hanbury, and match the values published for the
challenge to within 5e-7 (the rounding of the published values).

| Column | Metric | Better |
|---|---|---|
| `Dice` | Dice coefficient, 2TP / (2TP + FP + FN) | higher |
| `Jaccard` | Jaccard index, TP / (TP + FP + FN) | higher |
| `VolSim` | Volumetric similarity, 1 - abs(FN - FP) / (2TP + FP + FN) | higher |
| `MI` | Mutual information between the two binary label maps, in bits | higher |
| `bAVD` | Balanced average Hausdorff distance | lower |

`bAVD` is the balanced average Hausdorff distance of Aydin et al. (2021), called bAVD in
EvaluateSegmentation. For reference voxels *G* and predicted voxels *S*,

```
bAVD = ( sum over g in G of d(g, S)  +  sum over s in S of d(s, G) ) / ( 2 |G| )
```

where *d(x, Y)* is the Euclidean distance from voxel *x* to the nearest voxel of *Y*. Both
directed sums are divided by the number of reference voxels |G|; this balancing is what
removes the ranking bias of the ordinary average Hausdorff distance, which divides each sum
by the size of its own set. Voxels shared by both masks contribute zero, so only the
disagreement voxels (false negatives and false positives) are summed, each measured to the
6-connected surface of the other mask. A prediction with no foreground gets `inf`.

### Vessel-specific metrics

| Column | Metric | Better |
|---|---|---|
| `clDice` | Centreline Dice: harmonic mean of `clPrecision` and `clRecall` (Shit et al., 2021) | higher |
| `clPrecision` | Fraction of the predicted centreline inside the reference (topology precision) | higher |
| `clRecall` | Fraction of the reference centreline inside the prediction (topology sensitivity) | higher |
| `clRecall_r_le1`, `_r_1to2`, `_r_2to3`, `_r_gt3` | `clRecall` restricted to reference centreline voxels with local radius at most 1, 1 to 2, 2 to 3 and above 3 voxels | higher |
| `BranchRecall_50`, `BranchRecall_80` | Fraction of reference branches whose centreline is at least 50% or 80% covered by the prediction | higher |
| `BranchRecall_50_r_le1` (and the other radius bins) | `BranchRecall_50` for branches of median radius in that bin | higher |
| `BranchCoverage_mean` | Mean coverage of the reference branches | higher |
| `beta0_err` | Absolute difference in the number of connected components | lower |
| `BettiErr0`, `BettiErr1` | Mean absolute error of the Betti numbers beta0 (components) and beta1 (loops) over 64-voxel patches that contain reference foreground | lower |
| `LargestCCFraction` | Share of the predicted foreground in its largest component | higher |
| `GTCC_detected_frac` | Fraction of reference components touched by the prediction | higher |
| `PredCC_spurious_frac` | Fraction of predicted components that do not touch the reference | lower |
| `NSD_1vox`, `NSD_2vox` | Normalised surface Dice at a tolerance of 1 and 2 voxels | higher |
| `ASSD` | Average symmetric surface distance | lower |
| `HD95` | 95th percentile symmetric Hausdorff distance | lower |
| `clDice_cc`, `clPrecision_cc` | Component-preserving variants of clDice and clPrecision (see below) | higher |

Implementation details:

- Centrelines are computed with the 3D thinning of scikit-image (`skeletonize`), as in the
  reference clDice implementation. The local radius at each reference centreline voxel is its
  Euclidean distance to the background.
- Branches are the maximal chains of centreline voxels between junctions and end points
  (plus closed loops). Terminal spurs shorter than 5 voxels are discarded as thinning
  artefacts. These are topological branches of the skeleton, not anatomically named vessels.
- Betti numbers are computed per patch: beta0 from 26-connected foreground components, beta1
  from the Euler characteristic and the enclosed background cavities (6-connected).
- scikit-image's 3D thinning can delete a small, compact component entirely, which makes the
  standard `clPrecision` blind to speckle noise made of such blobs. The `_cc` variants restore
  one centreline voxel per deleted component. The standard values are the ones reported; the
  `_cc` values are provided as a sensitivity check.

### Metric sets

The statistics, tables and figures are produced for one metric set at a time.

| Set | Metrics |
|---|---|
| `challenge` | Dice, Jaccard, VolSim, MI, bAVD |
| `vessel` | all vessel-specific metrics except the `_cc` variants |
| `consolidated` (default) | Dice, bAVD, clDice, clPrecision, clRecall_r_le1, BranchRecall_50, BettiErr1: one metric per evaluation axis, the set recommended in the paper |
| `paper` | the challenge five plus clDice, clPrecision, clRecall, clRecall_r_le1, BranchRecall_50, BettiErr1, PredCC_spurious_frac and NSD_1vox, as compared in the paper |
| `all` | `challenge` and `vessel` together |

## Statistical analysis

The analysis follows the paper. All tests are run on all cases pooled across datasets; a
case enters a metric's analysis only if every method has a value for it.

- **Omnibus test and effect size.** For each metric, the methods are ranked within each case
  and compared with the Friedman test. Kendall's coefficient of concordance *W* is reported
  as its effect size and as the measure of how strongly a metric separates the methods.
- **Post hoc comparisons.** Conover-Friedman pairwise tests with Holm correction within each
  metric. The number of pairs with adjusted *p* below `alpha` is reported, and critical
  difference diagrams join methods that are not significantly different.
- **Comparison with baselines.** Each method is compared with each baseline by a two-sided
  Wilcoxon signed-rank test over cases, Holm-corrected within each metric. Zero differences
  are discarded (SciPy's default); identical results get *p* = 1.
- **Redundancy.** Within each case the methods are ranked by every metric, and the Spearman
  correlation between the rankings of each pair of metrics is computed (equivalent to
  averaging the per-case correlations). Lower-is-better metrics are sign-flipped first, so a
  positive value always means agreement.
- **Ranking agreement.** Each metric orders the methods by their mean rank. Kendall's tau
  between that order and the order given by Dice, with a 95% interval from a bootstrap over
  cases (`n_bootstrap` resamples, `random_seed`), shows how much a metric would change the
  outcome of an evaluation.
- **Expert agreement.** When `expert_ratings` is given, the per-method median of each metric
  is correlated (Spearman) with the median expert rating across methods, for each dataset and
  rating criterion, with Holm correction over the metrics within each column. The ratings
  file can hold either per-method median ratings (columns `Dataset`, `Method` and one column
  per criterion) or individual ratings (columns `Dataset`, `Volume`, `Method`, `Rater` and
  one column per criterion). Individual ratings are averaged over raters for each volume and
  method, and the median over volumes is taken; only volumes rated for every method are
  used. With individual ratings, two tables are written: `metric_expert_correlation`, on the
  rated volumes that also have a reference segmentation (so that ratings and metrics describe
  the same volumes), and `metric_expert_correlation_all_rated`, on every fully rated volume.
  `expert_rating_gate` optionally ties one criterion to another: `{Q1: Q2}` counts a rater's
  Q1 as 0 wherever that rater gave Q2 = 0.
- **Consolidated ranking.** The mean of the per-metric mean ranks over the chosen metric set.

## Reproducing the paper

### From the published per-case results (no image data)

[`paper_results/`](paper_results) holds everything needed:

| File | Content |
|---|---|
| `metrics_percase.csv` | Every metric for the 18 methods on the 11 test cases (4 from the Open dataset and 7 from the Secret dataset). |
| `expert_ratings_per_volume.csv` | The individual expert ratings: three raters (pseudonymised as R1 to R3), 18 methods, Q1 (small vessel delineation) and Q2 (freedom from noise), each from 0 (unacceptable) to 5 (excellent). Volume yv98 was rated for only seven methods and is therefore not used. |
| `reference_sensitivity/` | Per-case results of the reference-sensitivity analysis (see below). |

To regenerate the statistics, tables and figures of the paper:

```bash
smile-uhura stats --config configs/paper_results.yaml --metric-set paper
smile-uhura stats --config configs/paper_results.yaml --metric-set consolidated
smile-uhura stats --config configs/paper_results.yaml --metric-set challenge
```

Each run writes to `outputs/paper_results/` (copy the folder between runs to keep all
three). The `paper` set gives the Kendall's *W* figure, the redundancy heatmap, the ranking
agreement with Dice and the box plots. The `consolidated` set gives the seven-metric analyses
and ranking, and the two expert-correlation tables: `metric_expert_correlation` (Table A.21,
the 11 rated volumes with a reference segmentation) and
`metric_expert_correlation_all_rated` (Table A.22, all 17 fully rated volumes). The
`challenge` set gives the analyses of the five challenge metrics, including their mean-rank
table in `consolidated_ranking.csv`.

### Reference-sensitivity analysis (Appendix E)

This analysis asks how much the ranking of the methods depends on the manual reference. Every
method is rescored against four altered versions of each reference: the reference plus all
voxels predicted by at least 9 or at least 12 of the 18 methods (consensus-augmented), the
reference dilated by one voxel, and the reference after a morphological opening. The method
ranking under each version is compared with the original one (Kendall's tau of the mean-rank
orderings and the largest change in rank position), for the seven-metric set and for the five
challenge metrics. The two scripts are in
[`scripts/reference_sensitivity/`](scripts/reference_sensitivity):

```bash
# summary and the three LaTeX tables of Appendix E, from the published per-case results
python scripts/reference_sensitivity/analyse.py

# recompute the per-case results from the image data (one case per call)
python scripts/reference_sensitivity/compute.py --config configs/reproduce_paper.yaml \
    --dataset Open --case sub001 --out outputs/reference_sensitivity/cases
python scripts/reference_sensitivity/analyse.py --results outputs/reference_sensitivity/cases
```

`analyse.py` first checks that the unperturbed condition reproduces `metrics_percase.csv`,
then writes `ranking_stability.csv`, `tab_sens_main.tex`, `tab_sens_metric.tex` and
`tab_sens_pos.tex` to `outputs/reference_sensitivity/`. `compute.py` scores every method
five times per case and keeps the predictions of all methods for that case in memory, so it
takes several times longer than the main metric computation.

### From the image data

The Open dataset is available on [Synapse](https://www.synapse.org/uhura). The Secret dataset
and the submitted predictions are held by the organisers. With the data laid out as described
at the top of [`configs/reproduce_paper.yaml`](configs/reproduce_paper.yaml):

```bash
export SMILE_UHURA_DATA=/path/to/data          # PowerShell: $env:SMILE_UHURA_DATA = "C:\path\to\data"
smile-uhura run --config configs/reproduce_paper.yaml --metric-set paper
```

The full computation takes about 25 seconds per case and method on a desktop computer
(roughly 1.5 hours for the 198 case-method pairs).

### What was used for the paper

The challenge metrics were originally computed during the challenge with the EvaluateSegmentation
tool; this package reimplements them and reproduces those values. The vessel-specific
metrics, all statistical analyses, tables and figures of the paper were produced with this
package and with the reference-sensitivity scripts above. The development scripts that
preceded the package have been folded into it and are not published separately.

## Testing

```bash
pytest
```

- `tests/test_metrics.py` checks the metric engine on synthetic volumes (cubes, a torus, a
  branching tree, a broken branch, a spurious blob).
- `tests/test_paper_results.py` checks that the statistics computed from `paper_results/`
  match the values reported in the paper (Kendall's *W*, number of significant pairs, ranking
  agreement with bootstrap intervals, redundancy, both expert-correlation tables with their
  Holm-adjusted *p*-values, and the reference-sensitivity table), and checks the handling of
  repeated case IDs, the significance level and the escaping of names.
- With `SMILE_UHURA_DATA` set, `test_full_reproduction` also recomputes every metric from the
  images and compares it with `paper_results/`.

## Notes and limitations

- Everything is reported in voxels. The SMILE-UHURA data are 0.3 mm isotropic, so 1 voxel
  corresponds to 0.3 mm; convert with your own voxel spacing if you need physical units.
  Spacing in the NIfTI headers is not used, which keeps results independent of header errors.
  Because of this, the distance-based metrics assume isotropic voxels; resample anisotropic
  data to an isotropic grid before evaluating it.
- The calibre bins and patch size are defined in voxels and were chosen for 0.3 mm data; they
  are constants at the top of `smile_uhura/metrics/core.py` and can be changed there.
- Rank-based tests have little power with few cases. The paper therefore tests only on the
  pooled cohort and reports per-dataset results descriptively.
- Expert ratings are not a computable metric. The pipeline only correlates ratings you
  supply with the metrics.

## Citation

If you use this pipeline or the SMILE-UHURA data, please cite the challenge paper, which has
been accepted for publication in *Medical Image Analysis*:

```bibtex
@article{chatterjee2026smileuhura,
  title   = {{SMILE-UHURA} Challenge - Small Vessel Segmentation at Mesoscopic
             Scale from Ultra-High Resolution {7T} Magnetic Resonance Angiograms},
  author  = {Chatterjee, Soumick and
            Mattern, Hendrik and
            Dörner, Marc and
            Sciarra, Alessandro and
            Dubost, Florian and
            Schnurre, Hannes and
            Khatun, Rupali and
            Yu, Chun-Chih and
            Hsieh, Tsung-Lin and
            Tsai, Yi-Shan and
            Fang, Yi-Zeng and
            Yang, Yung-Ching and
            Huang, Juinn-Dar and
            Xu, Marshall and
            Liu, Siyu and
            Ribeiro, Fernanda L. and
            Bollmann, Saskia and
            Chintalapati, Karthikesh Varma and
            Radhakrishna, Chethan Mysuru and
            Kumar, Sri Chandana Hudukula Ram and
            Sutrave, Raviteja and
            Qayyum, Abdul and
            Mazher, Moona and
            Razzak, Imran and
            Rodero, Cristobal and
            Niederer, Steven A. and
            Lin, Fengming and
            Xia, Yan and
            Wang, Jiacheng and
            Qiu, Riyu and
            Wang, Liansheng and
            Yazdan Panah, Arya and
            El Jurdi, Rosana and
            Fu, Guanghui and
            Arslan, Janan and
            Vaillant, Ghislain and
            Valabregue, Romain and
            Dormont, Didier and
            Stankoff, Bruno and
            Colliot, Olivier and
            Vargas, Luisa and
            Chacón, Isai Daniel and
            Pitsiorlas, Ioannis and
            Arbeláez, Pablo and
            Zuluaga, Maria A. and
            Schreiber, Stefanie and
            Speck, Oliver and
            Nürnberger, Andreas},
  journal = {Medical Image Analysis},
  year    = {2026},
  note    = {Accepted for publication}
}
```

The preprint is available on arXiv:

```bibtex
@article{chatterjee2024smileuhura,
  title   = {{SMILE-UHURA} Challenge - Small Vessel Segmentation at Mesoscopic
             Scale from Ultra-High Resolution {7T} Magnetic Resonance Angiograms},
  author  = {Chatterjee, Soumick and others},
  journal = {arXiv preprint arXiv:2411.09593},
  year    = {2024}
}
```

The Open dataset can be cited as:

```bibtex
@misc{chatterjee2022smileuhuradata,
  title     = {{SMILE-UHURA}: Small Vessel Segmentation at Mesoscopic Scale from
               Ultra-High Resolution {7T} Magnetic Resonance Angiograms},
  author    = {Chatterjee, Soumick and Mattern, Hendrik and Dubost, Florian and
               Schreiber, Stefanie and N{\"u}rnberger, Andreas and Speck, Oliver},
  publisher = {Synapse},
  doi       = {10.7303/SYN47164761},
  year      = {2022}
}
```

To cite the software itself, use its Zenodo archive (this DOI is for v1.0.1, the version
used for the paper):

```bibtex
@software{smileuhura_pipeline_2026,
  title     = {{SMILE-UHURA} evaluation pipeline: evaluation and benchmarking of {3D}
               vessel segmentation},
  author    = {Chatterjee, Soumick and Mattern, Hendrik and Dubost, Florian and
               Schreiber, Stefanie and N{\"u}rnberger, Andreas and Speck, Oliver},
  publisher = {Zenodo},
  version   = {1.0.1},
  doi       = {10.5281/zenodo.25017591},
  url       = {https://doi.org/10.5281/zenodo.25017591},
  year      = {2026}
}
```

The same information is in [`CITATION.cff`](CITATION.cff), which GitHub shows as "Cite this
repository".

Please also cite the works behind the metrics you report, in particular Taha and Hanbury
(2015, EvaluateSegmentation), Aydin et al. (2021, balanced average Hausdorff distance), Shit
et al. (2021, clDice) and Nikolov et al. (2021, normalised surface Dice).

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
