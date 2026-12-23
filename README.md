# Embedded AI and Edge Computing — Simulation Labs

Two complete Google Colab practicals designed for undergraduate engineering students. No boards, physical sensors, external datasets, GPU or API credentials are required.

| Experiment | Notebook | Notes |
|---|---|---|
| 01 — Cloud vs Edge AI | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/embedded-ai/blob/main/Experiment_01_Cloud_vs_Edge_AI.ipynb) · [Notebook](Experiment_01_Cloud_vs_Edge_AI.ipynb) | [Complete line-by-line notes](Experiment_01_Cloud_vs_Edge_AI_Detailed_Notes.md) |
| 02 — Simulated Edge Inference Benchmark | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/embedded-ai/blob/main/Experiment_02_Simulated_Edge_Inference_Benchmark.ipynb) · [Notebook](Experiment_02_Simulated_Edge_Inference_Benchmark.ipynb) | [Complete line-by-line notes](Experiment_02_Simulated_Edge_Inference_Benchmark_Detailed_Notes.md) |

## Quick start

1. Open either Colab link above, or download the corresponding .ipynb and upload it at [Google Colab](https://colab.research.google.com/).
2. Click Connect. Select Python 3 and CPU/no accelerator if necessary.
3. Run the first code cell, then each following code cell with Shift+Enter (or Runtime → Run all).
4. Read the theoretical explanation before each code cell and the individual line explanations after it.
5. Inspect the tables and plots. The final code cell writes CSV output under exp01_results or exp02_results in the runtime. Download these from the Files pane.
6. Save your own copy in Drive, change at least one simulation assumption, rerun the notebook, and document the changes to the results.

## What you learn

- Experiment 1: train a binary fault classifier on synthetic sensor features, compare identical predictions across Cloud and Edge, model communication latency, p95, required uplink capacity, deadline success, payload sensitivity and offline behavior.
- Experiment 2: train two neural classifiers on synthetic data, verify a NumPy forward pass, measure inference timing **on the Python host only**, and calculate modeled latency, throughput and RAM feasibility for three fictional edge-device profiles.
- Both: machine learning fundamentals, reproducibility, fair comparisons, model assumptions, interpretation, practice tasks and viva questions.

## Validation

See [sample results and verification](Validation_Results.md). All code cells were successfully executed in a local Python CPU environment. The notebooks use NumPy, pandas, Matplotlib and scikit-learn; timing results vary by runtime. The virtual network and device parameters are deliberately illustrative rather than real hardware specifications.

## Official references

- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [NumPy](https://numpy.org/doc/stable/)
- [pandas](https://pandas.pydata.org/docs/)
- [Matplotlib](https://matplotlib.org/stable/)
- [scikit-learn](https://scikit-learn.org/stable/)
