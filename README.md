# DAIA: Replication Material

Replication material for the manuscript **"When Can You Trust a Detection Threshold? Label-Side Truncation and the Boundary of Trust"** (submitted to *Applied Intelligence*).

The study examines operating-point maintenance for object detectors when labels are confirmed with delay. Pending defects are counted as false alarms during threshold calibration, biasing the operating point toward over-strict thresholds. The repository contains the experiment and evaluation code, derived split metadata, frozen result JSONs, per-image prediction caches, and figure-generation code used in the paper.

Raw datasets (DeepPCB, NEU-DET, DAGM 2007 Class1), trained model weights, and training logs are not redistributed; they remain available from their original sources. Derived split metadata, YOLO-format label files for the evaluated `test`, `cal`, and `stream` partitions, and prediction caches needed to reproduce the reported tables and figures are included.

## Repository layout

```text
code/                    Experiment, evaluation, and analysis scripts (Python)
code/code_neu/           NEU-DET variants of the training/evaluation modules
data/yolo/               DeepPCB split.json, meta.json, and labels/{test,cal,stream}/
data/neu/                NEU-DET split.json, meta.json (arrival-order protocol), and labels/{test,cal,stream}/
data/neu_s/              NEU-DET stratified split.json and meta.json (protocol S)
data/dagm/               DAGM 2007 Class1 conversion metadata
runs/                    Frozen result JSONs used for figures, tables, and claims
runs/preds/              Cached DeepPCB per-image predictions (54 files)
runs/neu_s_preds/        Cached NEU-DET protocol-S per-image predictions (36 files)
manuscript/figures/      Figure PDFs corresponding to the paper (fig1..fig7)
requirements.txt         Python dependencies
LICENSE                  MIT License
```

All scripts resolve the repository root relative to `__file__`; no machine-specific absolute paths are required.

## Quick start: regenerate figures and summary statistics

No GPU or raw dataset is needed for this part. Figure generation requires a LaTeX installation with `pdflatex` in `PATH` (the paper figures use the PGF backend).

```bash
python -m pip install -r requirements.txt

python code/make_figures.py          # writes manuscript/figures/fig1..fig7.pdf
python code/make_tables_neus.py      # prints LaTeX table rows
python code/certification_bound.py   # finite-sample certification boundary (Table 9)
python code/regime_map.py            # 72-cell threshold-source regime map (Figure 4)
python code/qtc_full.py              # full two-branch QTC baseline (Table 14/16, Figure 7)
python code/nonentry_stress.py       # heterogeneous non-entry stress test
python code/paired_stats_dedup.py    # pooled cold-start statistics (10 deduplicated runs)
python code/baseline_paired.py       # paired complete-history vs lag summary
python code/policy_table.py          # unified three-tier retrospective policy table
python code/fp_accounting.py         # realised false alarms for auxiliary arms
python code/multiplicity.py          # multiplicity-adjusted near-completion tests
python code/sensitivity_checks.py    # backlog-size, delay-law and IoU sensitivity
```

`make_figures.py` reads result JSONs under `runs/`, including `runs/qtc_full.json` for Figure 7 and `runs/regime_map.json` for Figure 4, and writes the seven figure PDFs plus `runs/figure_source_cells.json`.

All analysis scripts read cached predictions from `runs/preds/` (DeepPCB) and `runs/neu_s_preds/` (NEU-DET protocol S). The full training pipeline additionally requires the raw datasets and a GPU.

## Paper table and figure map

| Paper item | Main result files | Generator |
|---|---|---|
| Table 2 main F1 | `seed_eval_dp*.json`, `seed_eval_neus*.json` | `make_tables_neus.py` |
| Table 3 snapshot / Table 4 AP50 | `snapshot_accounting.json`, `map_from_preds.json` | `snapshot_accounting.py`, `make_tables_neus.py` |
| Table 5 arrival-order stress | `seed_eval_neu*.json`, `neua_summary.json` | `make_tables_neus.py`, `neus_summary.py` |
| Table 6 threshold-source baselines | `baseline_heuristics*.json`, `baseline_paired.json` | `eval_baselines.py`, `baseline_paired.py` |
| Tables 7-8 Tier-2 rule and policy | `rule_backtest*.json`, `policy_table.json` | `rule_backtest.py`, `policy_table.py` |
| Table 9 certification boundary | `certification_bound.json` | `certification_bound.py` |
| Table 10 confirmation-policy shift | `confirmation_shift*.json` | `confirmation_shift.py` |
| Table 11 rolling guardrail | `rolling_guardrail*.json` | `rolling_guardrail.py` |
| Tables 12-13 budget and density | `neus_budget_sweep.json`, `calibration_density.json`, `seed_eval_*_calbudget.json`, `rule_backtest_calbudget*.json` | `code/code_neu/budget_sweep_neus.py`, `check_density.py`, `eval_seeds_calbudget.py`, `rule_backtest_calbudget.py` |
| Table 14 QTC | `qtc_full.json`, `qtc_full_summary.json`, `qtc_baseline*.json` | `qtc_full.py`, `qtc_baseline.py`, `make_tables_neus.py` |
| Table 15 DF-CRC | `conformal_baseline_dp.json`, `conformal_baseline_neus.json` | `conformal_baseline.py` |
| Table 16 auxiliary false alarms | `fp_accounting.json` | `fp_accounting.py` |
| Table 17 Audit@25 | `audit25.json`, `audit25_matched.json` | `audit25.py`, `audit25_matched.py` |
| Figure 1 problem schematic | schematic | `make_figures.py` |
| Figure 2 main F1 | `seed_eval_*.json`, `neus_budget_sweep.json` | `make_figures.py` |
| Figure 3 recovery efficiency | `seed_eval_*.json`, `paired_stats_dedup.json` | `make_figures.py` |
| Figure 4 regime map | `regime_map.json` | `make_figures.py` |
| Figure 5 budget sweep | `neus_budget_sweep.json` | `make_figures.py` |
| Figure 6 operating rule | `rule_backtest.json`, `sweep_t.json` | `make_figures.py` |
| Figure 7 QTC comparison | `qtc_full.json` | `make_figures.py` |

## Result files in `runs/`

| Files | Content |
|---|---|
| `seed_eval_dp*.json`, `seed_eval_neus*.json` | Main protocol B/S results: DeepPCB and NEU-DET, YOLOv8n/YOLOv8s/Faster R-CNN, 3 seeds |
| `seed_eval_dp_y8n_5seed.json`, `y8n_5seed_check.json` | Five-seed precision checks |
| `seed_eval_neu*.json`, `neua_summary.json` | Arrival-order protocol O stress case on NEU-DET |
| `neus_budget_sweep.json`, `neu_budget_sweep.json` | False-alarm-budget sweep |
| `sens_confirm.json`, `sens_confirm_neus*.json` | Confirmation and high-completeness sensitivity checks |
| `sensitivity_checks.json`, `calibration_density.json` | Backlog-size, delay-law, IoU-threshold, and budget-density sensitivity checks |
| `baseline_heuristics*.json`, `baseline_paired.json` | Threshold-source baselines and paired complete-history comparisons |
| `audit25.json`, `audit25_matched.json` | 25-image deployment audit and matched same-image comparison |
| `paired_stats*.json`, `multiplicity.json` | Paired tests, bootstrap intervals, MDE, and multiplicity sensitivity |
| `rule_backtest*.json`, `policy_table.json` | Tiered decision-rule backtest and unified retrospective policy table |
| `confirmation_shift*.json`, `rolling_guardrail*.json` | Confirmation-policy stress test and rolling deployment guardrail |
| `qtc_baseline*.json`, `qtc_stale_*.json`, `qtc_full*.json` | Quantile-transfer, stale-transfer, and full two-branch QTC baselines |
| `certification_bound.json`, `regime_map.json`, `nonentry_stress*.json` | Finite-sample certification, regime map, and heterogeneous non-entry stress results |
| `conformal_baseline_*.json` | Delayed-feedback conformal diagnostic baseline (DF-CRC) |
| `count_correction_*.json` | Count-correction diagnostic |
| `snapshot_accounting.json`, `fp_accounting.json` | Calibration-snapshot vs deployment realised false-alarm accounting |
| `dagm_external*.jsonl`, `dagm_external*_summary.json` | DAGM 2007 Class1 external directional checks |
| `schedule.json`, `neu_schedule.json`, `neu_s_schedule.json` | Delayed-confirmation schedules for DeepPCB / NEU-DET protocols |
| `map_from_preds.json`, `figure_source_cells.json`, `recovery_ratio.json` | Parsed intermediate summaries used by figures and tables |

Data split metadata in `data/*/` contains the image stems assigned to calibration, stream, and test partitions, plus per-box metadata used by the delayed-confirmation simulation. Image files are not included; the YOLO-format label `.txt` files for the `test`, `cal`, and `stream` partitions of DeepPCB and NEU-DET are included under `data/*/labels/`, so the Quick start scripts run without the raw datasets. Prediction caches in `runs/preds/` and `runs/neu_s_preds/` contain per-image detection scores and boxes for the evaluated detectors and seeds.

## Full experimental pipeline (requires raw datasets and GPU)

1. **DeepPCB**: download from <https://github.com/tangsanli5201/DeepPCB> and place `PCBData/` at `data/raw/DeepPCB-master/PCBData` (or pass `--raw`).
2. **NEU-DET**: download from the dataset page at <http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/> and create `data/raw/neudet.zip` containing a top-level folder with `ANNOTATIONS/`, `IMAGES/`, `Validation_Annotations/`, and `Validation_Images/`.
3. Prepare datasets and delayed-confirmation arms:

```bash
python code/prepare_yolo.py
python code/prepare_neu.py
python code/build_arms.py
python code/build_neu_strat.py
```

4. Train, cache predictions, and evaluate (see `code/run_arms.py`, `code/cache_seeds.py`, and `code/eval_seeds.py`). The exact command lines used for the three seeds are documented in the script headers.

## License

This repository is released under the MIT License; see `LICENSE`.

## Contact

Corresponding author: Bingli Hu (`hubingli@jjput.edu.cn`), School of Economics and Management, Jiujiang Polytechnic University of Science and Technology.