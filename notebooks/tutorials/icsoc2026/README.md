# Distributed Intelligence in the Computing Continuum

This tutorial describes a complete feedback cycle for an adaptive stream processing service that optimizes its performance throughout evolving requirements. The core phases of this cycle, following the traditional MAPE-K loop, are:

1. **Monitor**: Collect service telemetry
2. **Analyze**: Regression analysis of structural knowledge
3. **Plan**: Intent-based inference
4. **Execute**: Service scaling

Note that this abstract cycle can be implemented through various technologies and the ones presented in this tutorial present only one of many possibilities.

![Friction_Gravity-SummerSOC_Cycle.jpg](img/Friction_Gravity-SummerSOC_Cycle.jpg)

To reduce the experimental overhead of this tutorial, we do not actually run any physical services; instead, we operate on a prerecorded dataset that tracks the service behavior during runtime. Interested participants can find the complete experimental platform in this [repository](github.com/borissedlak/elastic-workbench).

## Run in Google Colab

Open the notebooks in order and select _Runtime > Run all_. Each notebook asks for access to your Google Drive, where it stores a copy of this repository so that later notebooks can read the files written by earlier ones. Wait until a notebook has finished before starting the next one.

| Phase | Link |
|---|---|
| 1. Monitor | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/borissedlak/composable-autonomous-offerings/blob/main/notebooks/tutorials/icsoc2026/1_monitor_notebook.ipynb) |
| 2. Analyze | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/borissedlak/composable-autonomous-offerings/blob/main/notebooks/tutorials/icsoc2026/2_analyze_notebook.ipynb) |
| 3. Plan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/borissedlak/composable-autonomous-offerings/blob/main/notebooks/tutorials/icsoc2026/3_plan_notebook.ipynb) |
| 4. Execute | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/borissedlak/composable-autonomous-offerings/blob/main/notebooks/tutorials/icsoc2026/4_execute_notebook.ipynb) |

## Local setup

Optionally, create a new Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```


Install the project dependencies:

```bash
pip install -r requirements.txt
```