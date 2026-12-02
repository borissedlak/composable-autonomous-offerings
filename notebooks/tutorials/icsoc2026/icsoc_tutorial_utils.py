"""Steps of the ICSOC 2026 tutorial notebook; the notebook itself only calls these functions."""
import sys
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

from agent.components import GaussianProcess, RASK
from agent.components.GaussianProcess import GASK, get_empirical_variable_bounds
from agent.components.SLORegistry_v2 import calculate_weighted_SLO_F
from agent.components.commons import ServiceID, ServiceType, ServiceVar, SloSet

SERVICES = [ServiceType.QR, ServiceType.CV, ServiceType.PC]

# Variables that determine max_tp per service in this tutorial
VARIABLE_DEPENDENCIES = {
    ServiceType.QR: {'max_tp': sorted(['cores', 'data_quality'])},
    ServiceType.CV: {'max_tp': sorted(['cores', 'model_size', 'data_quality'])},
    ServiceType.PC: {'max_tp': sorted(['cores', 'data_quality'])},
}

PROMETHEUS_URL = "http://localhost:9090"
# Prometheus stores every metric with the container_id label of the service that exposed it
SERVICE_IDS = {
    ServiceType.QR: ServiceID("localhost", ServiceType.QR, "elastic-workbench-qr-detector-1", port="8080"),
    ServiceType.CV: ServiceID("localhost", ServiceType.CV, "elastic-workbench-cv-analyzer-1", port="8081"),
    ServiceType.PC: ServiceID("localhost", ServiceType.PC, "elastic-workbench-pc-visualizer-1", port="8082"),
}

USE_GITHUB_IMAGES = "google.colab" in sys.modules  # set to True or False to force one source
GITHUB_IMAGE_URL = ("https://raw.githubusercontent.com/borissedlak/composable-autonomous-offerings/main/"
                    "notebooks/tutorials/icsoc2026/img/")


def get_tutorial_dependencies(service_type: ServiceType) -> dict:
    return VARIABLE_DEPENDENCIES.get(service_type, {})


def use_tutorial_dependencies() -> None:
    """Makes RASK and the GPs use VARIABLE_DEPENDENCIES instead of the library defaults."""
    # Both modules hold their own reference to the function, so both need to be replaced
    RASK.get_dependent_variable_mapping = get_tutorial_dependencies
    GaussianProcess.get_dependent_variable_mapping = get_tutorial_dependencies


def show_image(file_name: str) -> None:
    if USE_GITHUB_IMAGES:
        display(Image(url=GITHUB_IMAGE_URL + file_name))
    else:
        display(Image(filename=f"img/{file_name}"))


def short_name(service_type_value: str) -> str:
    return service_type_value.removeprefix('elastic-workbench-')


# ---------------------------------------------------------------- Monitor

def query_metrics(service_type: ServiceType, metric_names: List[str], period: str = "10s",
                  testbed_available: bool = False):
    """Queries the metrics of one service from Prometheus, averaged over `period`; prints the query if the testbed is down."""
    service = SERVICE_IDS[service_type]
    if testbed_available:
        from PrometheusClient import PrometheusClient
        return PrometheusClient(PROMETHEUS_URL).get_metrics(metric_names, service_id=service, period=period)

    print("Testbed not running. PrometheusClient.get_metrics would send this PromQL query:")
    print(f'avg_over_time({{__name__=~"{"|".join(metric_names)}",container_id="{service.container_id}"}}[{period}])')
    return None


def load_metrics_preview(path) -> pd.DataFrame:
    """Monitored metrics with short service names; for display only, the models need the full names."""
    df = RASK.preprocess_data(pd.read_csv(path))
    df = df[['timestamp', 'service_type', 'cores', 'data_quality', 'model_size', 'max_tp']]
    # Only the CV service has a model size; preprocess_data fills a placeholder value for the others
    is_cv = df['service_type'] == ServiceType.CV.value
    return df.assign(service_type=df['service_type'].map(short_name),
                     model_size=df['model_size'].astype(object).where(is_cv, None))


# ---------------------------------------------------------------- Analyze

def learn_and_draw_causal_graph(df_preprocessed: pd.DataFrame, service_type: ServiceType, variables: List[str],
                                algorithm: str = "PC") -> None:
    """Learns a causal DAG over `variables` from the metrics of one service and draws it.
    algorithm="PC" uses the PC algorithm of pgmpy; no other algorithm is implemented yet."""
    import logging
    import warnings

    import networkx as nx
    from tqdm import TqdmWarning

    if algorithm != "PC":
        raise ValueError(f"Unsupported structure learning algorithm '{algorithm}'; only 'PC' is implemented")

    # pgmpy imports tqdm.auto, which warns when ipywidgets is missing; the progress bar is disabled below anyway
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TqdmWarning)
        from pgmpy.causal_discovery import PC

    df_service = df_preprocessed[df_preprocessed['service_type'] == service_type.value][variables]

    # pgmpy logs the inferred data types at INFO level; keep only warnings and errors while fitting
    pgmpy_logger = logging.getLogger("pgmpy")
    previous_level = pgmpy_logger.level
    pgmpy_logger.setLevel(logging.WARNING)
    try:
        dag = PC(show_progress=False).fit(df_service).causal_graph_
    finally:
        pgmpy_logger.setLevel(previous_level)

    nx.draw(dag, nx.circular_layout(dag), with_labels=True, arrowsize=20, node_size=1500,
            node_color=['#a1b2ff', '#c46262', '#a1b2ff'])
    plt.show()


def plotted_iterations(n_iterations: int) -> List[int]:
    """Iterations whose QR model is plotted: after a quarter of the data and after all of it."""
    return [n_iterations // 4 - 1, n_iterations - 1]


def train_regression_models(df: pd.DataFrame, n_iterations: int, n_splits: int) -> List[RASK.RASK]:
    """Trains one RASK per iteration i on the first (i + 1) / n_splits of `df`; plots the QR model of selected iterations."""
    rm_list = []
    for i in range(n_iterations):
        # RASK(show_figures=True) would plot the models of all three services, so the QR plot is drawn below instead
        rm = RASK.RASK(show_figures=False)
        rm.init_models(df, data_density=(i + 1) / n_splits)
        rm_list.append(rm)

        if i in plotted_iterations(n_iterations):
            df_qr = rm.training_data[rm.training_data['service_type'] == ServiceType.QR.value]
            poly, model = rm.models[ServiceType.QR]['max_tp']
            RASK.draw_3d_plot_fast(df_qr, 'max_tp', VARIABLE_DEPENDENCIES[ServiceType.QR]['max_tp'], poly, model,
                                   ServiceType.QR)
    return rm_list


def train_gaussian_processes(df: pd.DataFrame, n_iterations: int, n_splits: int) -> List[dict]:
    """Trains one GP per service and iteration, on the same data shares as the RASK models; plots only QR."""
    import plotly.io as pio

    if "google.colab" not in sys.modules:  # Colab has no local browser; keep its inline renderer
        pio.renderers.default = 'browser'

    gp_list = []
    for i in range(n_iterations):
        gp_all_services = {}
        for s in SERVICES:
            draw_figures = s == ServiceType.QR and i in plotted_iterations(n_iterations)
            gp = GASK(s, create_figures=draw_figures, display_figures=draw_figures)
            gp.init_model(df, data_density=(i + 1) / n_splits)
            gp_all_services[s] = gp
        gp_list.append(gp_all_services)

        if (i + 1) % 4 == 0:
            print(f"Finished fitting {i + 1} / {n_iterations} of the Gaussian Processes")
    return gp_list


# ---------------------------------------------------------------- Plan

# Units of the SLO variables; data_quality is the frame resolution in px for QR and CV, PC has no common unit
SLO_UNITS = {ServiceVar.COST: 'cores', ServiceVar.PERFORMANCE: 'items/s'}
DATA_QUALITY_UNITS = {ServiceType.QR: 'px', ServiceType.CV: 'px'}


def _format_slo_target(var: ServiceVar, largest: float, weight: float, service_type: ServiceType) -> str:
    unit = DATA_QUALITY_UNITS.get(service_type, '') if var == ServiceVar.QUALITY else SLO_UNITS[var]
    value = f"{largest:.0f} {unit}".strip()
    # Fewer cores are better: fulfillment grows as the cores fall below the largest observed value
    target = f"as few as possible of {value}" if var == ServiceVar.COST else f"≥ {value}"
    return f"{target} ({weight:.0%} weight)"


def slo_example_table(df_preprocessed: pd.DataFrame, slos: List[SloSet],
                      service_type: ServiceType = ServiceType.QR) -> None:
    """Displays the SLO targets of each set, then the first observed state of `service_type` and its fulfillment."""
    # (min, max) of each variable over all observed states; the max is the "largest observed value" of the SLO fulfillment
    bounds = get_empirical_variable_bounds(df_preprocessed)[service_type]

    targets = pd.DataFrame({
        q.name: {f"SLO target for {v.value}": _format_slo_target(v, bounds[v][1], w, service_type)
                 for v, w in q.value.items()}
        for q in slos
    })

    row = df_preprocessed[df_preprocessed['service_type'] == service_type.value].iloc[0]
    state = {v: float(row[v.value]) for v in [ServiceVar.COST, ServiceVar.QUALITY, ServiceVar.PERFORMANCE]}
    observed = pd.DataFrame([{
        **{v.value: round(x, 2) for v, x in state.items()},
        **{f"SLO fulfillment ({q.name})": round(calculate_weighted_SLO_F(state, q.value, bounds), 3) for q in slos},
    }], index=[f"observed {short_name(service_type.value)} state"])

    display(targets)
    display(observed)


def count_training_samples(model: RASK.RASK, s: ServiceType) -> int:
    return int((model.training_data['service_type'] == s.value).sum())


def select_models_by_sample_size(rm_list: List[RASK.RASK], sample_sizes: List[int]) -> List[RASK.RASK]:
    """The models trained on exactly `sample_sizes` samples per service (counted for QR; all services have equal counts)."""
    return [rm for rm in rm_list if count_training_samples(rm, ServiceType.QR) in sample_sizes]


def _config_state(row: pd.Series, s: ServiceType) -> dict:
    state = {ServiceVar.COST: row['cores'], ServiceVar.QUALITY: row['data_quality']}
    return state | ({ServiceVar.MODEL: row['model_size']} if s == ServiceType.CV else {})


def infer_from_deployed_configurations(models: List[RASK.RASK], slos: List[SloSet],
                                       df_deployed: pd.DataFrame) -> pd.DataFrame:
    """For every model, SLO set and service, recommends the deployed configuration with the highest predicted
    SLO fulfillment, and adds the fulfillment measured when that configuration was deployed."""
    assignments = []
    for model in models:
        # Predicted and measured fulfillment use the same bounds: those of the data the model was trained on
        bounds = get_empirical_variable_bounds(model.training_data)
        for q in slos:
            for s in SERVICES:
                df_s = df_deployed[df_deployed['service_type'] == s.value]
                states = [_config_state(row, s) for _, row in df_s.iterrows()]
                predicted_tp = [model.predict(s, "max_tp", state) for state in states]
                predicted_f = [calculate_weighted_SLO_F(state | {ServiceVar.PERFORMANCE: tp}, q.value, bounds[s])
                               for state, tp in zip(states, predicted_tp)]
                best = int(np.argmax(predicted_f))
                measured_tp = df_s['max_tp'].iloc[best]

                assignments.append({
                    'n_samples': count_training_samples(model, s),
                    'slo_set': q.name,
                    'service_type': s.value,
                    'cores': states[best][ServiceVar.COST],
                    'data_quality': states[best][ServiceVar.QUALITY],
                    'model_size': states[best][ServiceVar.MODEL] if s == ServiceType.CV else None,
                    'p_max_tp': predicted_tp[best],
                    'p_fitness': predicted_f[best],
                    'm_max_tp': measured_tp,
                    'm_fitness': calculate_weighted_SLO_F(states[best] | {ServiceVar.PERFORMANCE: measured_tp},
                                                          q.value, bounds[s]),
                })
    df = pd.DataFrame(assignments)
    # pandas turns None into NaN in a numeric column; keep None for the services without a model size
    return df.assign(model_size=df['model_size'].astype(object).where(df['service_type'] == ServiceType.CV.value, None))


PREDICTED_GROUP, MEASURED_GROUP = 'Predicted (plan)', 'Measured (deployment)'
PREDICTED_ROWS = {'cores': 'cores', 'data_quality': 'data_quality', 'model_size': 'model_size',
                  'p_max_tp': 'max_tp (items/s)', 'p_fitness': 'SLO fulfillment'}
MEASURED_ROWS = {'m_max_tp': 'max_tp (items/s)', 'm_fitness': 'SLO fulfillment'}
COLUMN_KEYS = ['n_samples', 'slo_set']


def _rows_for_service(df_assignments: pd.DataFrame, s: ServiceType, row_labels: dict) -> pd.DataFrame:
    """Turns one row per (model, SLO set) into one column per (model, SLO set) and one row per quantity."""
    df_s = df_assignments[df_assignments['service_type'] == s.value].set_index(COLUMN_KEYS)
    table = df_s[list(row_labels)].rename(columns=row_labels).T
    table.columns = pd.MultiIndex.from_tuples([(f"{n} samples", q) for n, q in table.columns], names=['model', 'SLO set'])
    return table


def _style_with_separator(table: pd.DataFrame, s: ServiceType):
    """Draws a thick horizontal line above the first measured row."""
    first_measured = table.index[table.index.get_level_values(0) == MEASURED_GROUP][0]
    separator = 'border-top: 3px solid black'
    return (table.style
            .format(precision=2)
            .apply(lambda row: [separator if row.name == first_measured else ''] * len(row), axis=1)
            .map_index(lambda label: separator if label in (MEASURED_GROUP, first_measured[1]) else '', axis=0)
            .set_caption(short_name(s.value)))


def display_comparison_tables(df_assignments: pd.DataFrame, services: List[ServiceType] = SERVICES) -> None:
    """One table per service: predicted rows above, measured rows below a horizontal line."""
    for s in services:
        predicted_rows = {k: v for k, v in PREDICTED_ROWS.items() if k != 'model_size' or s == ServiceType.CV}
        table = pd.concat([_rows_for_service(df_assignments, s, predicted_rows),
                           _rows_for_service(df_assignments, s, MEASURED_ROWS)],
                          keys=[PREDICTED_GROUP, MEASURED_GROUP])
        display(_style_with_separator(table, s))


# ---------------------------------------------------------------- Execute

def scale_service(config: pd.Series, testbed_available: bool = False) -> None:
    """Applies one configuration to its service over the elasticity-strategy endpoints from es_registry.json;
    prints the requests if the testbed is down."""
    service = SERVICE_IDS[ServiceType(config['service_type'])]
    scaling_calls = [("/resource_scaling", {'cores': float(config['cores'])}),
                     ("/quality_scaling", {'data_quality': float(config['data_quality'])})]
    if service.service_type == ServiceType.CV:
        scaling_calls.append(("/model_scaling", {'model_size': float(config['model_size'])}))

    if testbed_available:
        from HttpClient import HttpClient

        http_client = HttpClient()
        for route, parameters in scaling_calls:
            http_client.call_ES_endpoint(service, route, parameters)  # sends an HTTP PUT in a background thread
        return

    print("Testbed not running. HttpClient().call_ES_endpoint(service, route, parameters) would send:")
    for route, parameters in scaling_calls:
        print(f"  PUT http://{service.host}:{service.port}{route} with params {parameters}")
