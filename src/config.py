"""Configuration parameters for Case Study 3: Accident Blackspots (Empirical Bayes)."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MAPS_DIR = OUTPUT_DIR / "maps"
CHARTS_DIR = OUTPUT_DIR / "charts"
TABLES_DIR = OUTPUT_DIR / "tables"
PRESENTATION_DIR = ROOT_DIR / "presentation"
PDF_DIR = ROOT_DIR / "output" / "pdf"

# Default assigned state (assumption: Colorado chosen for balanced 2016-2019 vs 2020-2021 coverage)
DEFAULT_STATE = "CO"

# Time windows required by Case Study 3
TRAIN_YEARS = (2016, 2017, 2018, 2019)
TEST_YEARS = (2020, 2021)

# Site clustering parameters (in meters)
INTERSECTION_EPS_M = 50.0     # DBSCAN radius for intersection-related crashes
STRETCH_BIN_M = 500.0         # Highway/road stretch segment length (500 m)
STRETCH_CROSS_BIN_M = 250.0   # Maximum transverse band, half the along-road length
MIN_SITE_YEARS_EXPOSURE = 4   # Number of years in train period (2016-2019)

# Assignment heuristic for weighting the dataset's 1-4 Severity field.
# These are not injury-cost weights or an official EPDO schedule.
SEVERITY_WEIGHTS = {
    1: 1.0,
    2: 2.0,
    3: 5.0,
    4: 10.0,
}

# Number of top blackspots to select for safety redesign
TOP_K_SITES = 50

# Site matching tolerances used only to attach held-out crashes to the train catalog.
INTERSECTION_MATCH_M = 75.0
STRETCH_MATCH_M = STRETCH_BIN_M / 2.0

# Sensitivity checks make the chosen site unit visible to reviewers.
INTERSECTION_SENSITIVITY_M = (25.0, 50.0, 75.0)
STRETCH_BIN_SENSITIVITY_M = (250.0, 500.0, 1000.0)
STRETCH_CROSS_BIN_SENSITIVITY_M = (125.0, 250.0, 500.0)
RANDOM_SEED = 20261204

# The Severity field is a traffic-impact class, not an injury outcome.
# Primary weights are an assignment heuristic; alternatives test rank sensitivity.
SEVERITY_WEIGHT_SCHEMES = {
    "linear_1_2_3_4": {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0},
    "moderate_1_2_4_8": {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0},
    "primary_1_2_5_10": {1: 1.0, 2: 2.0, 3: 5.0, 4: 10.0},
}

# Author / Presentation metadata
AUTHOR_NAME = "Ayush Singh"
INSTITUTION_NAME = "IIIT Kota"
