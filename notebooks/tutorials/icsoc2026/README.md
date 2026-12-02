# Building Autonomous Elastic Services

**A Hands-on Walk through the MAPE-K Loop, from Telemetry to Actions**

ICSOC 2026 Tutorial · Boris Sedlak and Víctor Casamayor-Pujol

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/borissedlak/composable-autonomous-offerings/blob/main/notebooks/tutorials/icsoc2026/icsoc2026_tutorial.ipynb)

## About

Services on edge devices must meet their Service Level Objectives (e.g., latency < 100 ms) despite limited resources. Instead of only adding resources, this tutorial scales services along multiple dimensions, such as the quality of the processed data, and trades these dimensions off against each other.

The notebook walks through a complete feedback cycle for adaptive stream processing services, following the MAPE-K loop:

| Phase | What the notebook does | Tooling |
|---|---|---|
| **Monitor** | Collect service telemetry | Prometheus |
| **Analyze** | Learn the structure between variables and train regression models | PC algorithm, polynomial regression, Gaussian processes |
| **Plan** | Infer the configuration that best fulfills the SLOs | Regression model + SLO fulfillment |
| **Execute** | Apply the configuration to the service | REST API |

The abstract cycle can be implemented with many technologies; the ones used here are only one possibility.

![MAPE-K cycle](img/Friction_Gravity-SummerSOC_Cycle.jpg)

To keep the tutorial lightweight, no physical services run; the notebook operates on a prerecorded dataset of three stream processing services (QR code scanning with OpenCV, object detection with YOLO, and mobile mapping from Lidar data). The complete experimental platform is available in the [elastic-workbench](https://github.com/borissedlak/elastic-workbench) repository, and an [interactive demo](https://borissedlak.github.io/percom-demo-2026/) summarizes how the models are built and used for inference.

## Run in Google Colab

Click the badge above, then select _Runtime > Run all_. The first cell downloads this repository into the Colab session and installs the missing packages. Files written by the notebook are deleted when the session ends.

## Local setup

Optionally, create a new Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies and Jupyter:

```bash
pip install -r requirements.txt
pip install jupyter
```

Start the notebook from the repository root, so that the `agent` package can be imported:

```bash
PYTHONPATH=$(pwd) jupyter notebook notebooks/tutorials/icsoc2026/icsoc2026_tutorial.ipynb
```

## Files

- `icsoc2026_tutorial.ipynb`: the tutorial notebook
- `icsoc_tutorial_utils.py`: the steps the notebook calls (training, inference, tables, testbed calls)
- `globals.py`: dataset paths and experiment parameters
