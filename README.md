# Drift or Attack? Auditing Self-Updating Network Detectors Against Slow Poisoning

Code and result tables for the paper of the same title (B. K. Chowdhury, Fred Intelligence Ltd., 2027).

Network detection and response (NDR) products learn a per-host baseline and retrain it every day so that it
follows normal drift. This repository contains the trace-driven simulation used in the paper: an attacker
raises a victim host's traffic slowly, so that each day looks normal against a baseline that has already
absorbed the day before, until exfiltration or scanning that would have been caught at once no longer raises
an alert. It also contains the defence studied in the paper, a population-referenced CUSUM **drift audit**
that flags hosts whose risk features drift away from their peers and keeps the flagged days out of training.

Everything runs on real traffic: two public datasets, replayed hour by hour, with the attacks injected into
the hosts' own traffic.

## Data (not included; please obtain it from the original sources)

| Dataset | What is used | Source |
|---|---|---|
| UGR'16 (Maciá-Fernández et al., *Computers & Security*, 2018, doi:10.1016/j.cose.2017.11.004) | 23 weekly NetFlow archives, 17.0 billion flows; hourly per-host features of persistently active hosts | <https://nesg.ugr.es/nesg-ugr16/> |
| CESNET-TimeSeries24 (Koumar et al., *Scientific Data* 12:338, 2025, doi:10.1038/s41597-025-04603-x), CC BY 4.0 | per-IP hourly series (`agg_1_hour`), 40 weeks | Zenodo record 13382427 |

The scripts fetch the data themselves (UGR'16 from a public mirror, set in `HF=` in `04_ugr16_pipeline.sh`;
CESNET streamed from Zenodo without storing the 40 GB archive). No traffic data are redistributed here.

## Requirements

Linux, Python 3 and the packages in `requirements.txt` (pinned to the versions used for the paper). The paper's runs used one 8-core Ubuntu server;
about 40 GB of free disk is enough, because each raw UGR'16 archive is deleted once it has been processed.

```bash
python3 -m venv ~/esorics/venv
~/esorics/venv/bin/pip install -r requirements.txt
mkdir -p ~/esorics/code && cp scripts/* ~/esorics/code/ && cd ~/esorics/code
```

## Steps

| Step | Command | Output |
|---|---|---|
| 1. UGR'16: download, verify (SHA-256), reduce each week to hourly host tables | `bash 04_ugr16_pipeline.sh` (uses `process_week.py`) | `~/esorics/data/ugr16/` |
| 2. Dataset statistics (flows, labels, malformed lines) | `python3 10_dataset_stats.py` | printed table |
| 3. UGR'16 host panel | `python3 07_build_panel.py` | `~/esorics/data/panel/panel_5min.parquet` |
| 4. CESNET-TimeSeries24 panel | `bash 13_cesnet_run.sh` (uses `13_cesnet_extract.py`) | `~/esorics/data/cesnet/` |
| 5. All simulations of the paper | `bash 14_rerun_v3.sh` | `~/esorics/results/v3/` |
| 6. Baseline defences and causal thresholds | `bash 15_defences.sh` | `~/esorics/results/def/` |
| 7. Detectors on UGR'16's real labelled traffic (July-August 2016) | `bash 16_label_run.sh` (uses `16_label_check.py`) | `~/esorics/results/labels/` |
| 8. Autoencoder detector, and fully causal runs (thresholds and audit limit fitted on the first 28 days) | `bash 17_final.sh` | `~/esorics/results/final/` |
| 9. LANL enterprise flows: coverage check only (Section 5) | `python3 18_lanl_extract.py` | `results/lanl_daily_coverage.csv` |
| 10. Figures | `python3 paper_figures.py ~/esorics/results/v3 --outdir figs` | `figs/fig1..fig4` |

Steps 1, 4, 5, 6, 7 and 8 start in the background and write their progress to `~/esorics/logs/`.
A single simulation can also be run directly, for example:

```bash
python3 08_sim.py --out out/ugr --victims 200 \
    --variants static/none,sliding/none,sliding/review:pop:90 --ramp-days 0,14,28,-1
python3 08_sim.py --dataset cesnet --panel ~/esorics/data/cesnet/panel --out out/ces --victims 200
```

`python3 08_sim.py --help` lists every option. The main ones:

* `--variants policy/audit,...`: retraining policy `static`, `sliding`, `filtered` (alerting hours left out),
  `trimmed` (top `--trim-q` scoring hours left out) or `clipped` (features clipped at median + `--clip-k`·MAD);
  audit `none`, `review:<ref>:<N>` (flagged days held out until an analyst approves after 3 days) or
  `strict:<ref>:<N>`, with reference `pop` (population) or `host`, and a budget of one flag per N host-days.
* `--ramp-days`: days the attacker takes to reach its goal; `0` = at once, `-1` = audit-aware attacker.
* `--W`, `--kappa`, `--seed`: training window (days), CUSUM slack, random seed.
* `--cal-days N`: set the alert thresholds on the first N evaluated days only (causal calibration).
* `--audit-cal-days N`: likewise for the audit limit.
* `--dets d1,pca,ae`: detectors (robust z, PCA subspace, per-host autoencoder).

## Results

`results/v3/<run>/` holds the tables behind every number in the paper:

* `summary.csv`: attack success and audit flag rates per detector, policy, audit, scenario and ramp;
* `gain.csv`: the same, restricted to victims where a static detector catches the at-once attack;
* `benign_daily.csv`: benign alerts per host and day (the alert budget is one per host-week);
* `runs.csv`: one row per simulated attack (victim, detector, policy, audit, scenario, ramp);
* `config.json`: all parameters of the run.

`ugr_main` and `ces_main` are the main runs; `ugr_seed2028`, `ugr_W7`, `ugr_W28`, `ugr_k025`, `ugr_k1` and
`ces_seed2028` are the sensitivity runs (Table 3). `results/def/<run>/` has the same tables for step 6:
`*_def` (trimmed and clipped retraining at their default settings), `*_strong` (25% trimmed, k = 2) and
`*_cal28` (thresholds fitted on the first 28 evaluated days). `results/sensitivity_table_v3.csv`,
`results/analyst_model.csv` and `results/table4_defences.csv` are the derived tables used in the text.
`results/labels/` holds step 7: `label_counts.csv` (labelled host-hours by kind and direction) and
`label_check.csv` (recall, recall at equal cost, AUC and lift of each detector and policy per label kind).
`results/final/` holds step 8: `ugr_ae` and `ces_ae` (the autoencoder) and `ugr_causal` and `ces_causal`
(thresholds and audit limit fitted on the first 28 evaluated days).

## Citation

If you use this code, please cite the paper (full reference to be added on publication):

```
B. K. Chowdhury, "Drift or Attack? Auditing Self-Updating Network Detectors Against Slow Poisoning", 2027.
```

## License

MIT, see `LICENSE`. The datasets keep their own licences and terms of use.
