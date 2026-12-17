"""
api/models/schemas.py
---------------------
Pydantic schemas — the typed contract between FastAPI and the Next.js frontend.

Design rule: every field name here is what the frontend will receive in JSON.
The frontend dev should import these types as-is to TypeScript interfaces.

Weeks are Brazilian epidemiological weeks (epi_year, epi_week), Sunday to
Saturday; week_start is the Sunday. See src/core/epiweek.py.
"""

from __future__ import annotations
from datetime import date, datetime
from enum import IntEnum
from typing import Optional
from pydantic import BaseModel, ConfigDict


# =============================================================================
# Model configuration
# =============================================================================

class Lag(IntEnum):
    """
    Past-sample windows the LSTM was trained with (MATLAB NBackSamples = [1 3:6]).
    1 -> i-1;  3 -> i-3..i-1;  4 -> i-4..i-2;  5 -> i-5..i-3;  6 -> i-6..i-4.
    Any other value is invalid: lag=2 would include week i itself (target leakage).
    """
    ONE   = 1
    THREE = 3
    FOUR  = 4
    FIVE  = 5
    SIX   = 6


# =============================================================================
# Neighborhood
# =============================================================================

class NeighborhoodOut(BaseModel):
    id:        int
    name:      str
    latitude:  Optional[float] = None
    longitude: Optional[float] = None

    model_config = ConfigDict(from_attributes=True)


# =============================================================================
# Dengue cases  — GET /casos/{neighborhood_id}
# =============================================================================

class DengueCaseOut(BaseModel):
    neighborhood_id: int
    week_start:      date            # Sunday that starts the epidemiological week
    epi_year:        int
    epi_week:        int
    case_count:      Optional[int] = None

    model_config = ConfigDict(from_attributes=True)


class DengueCaseSeriesOut(BaseModel):
    neighborhood_id:   int
    neighborhood_name: str
    series:            list[DengueCaseOut]


# =============================================================================
# Ovitrap readings  — GET /ovitrampas/{neighborhood_id}
# OPI and EDI are returned together (same source) but labelled separately
# so the frontend can choose which to display
# =============================================================================

class OvitrapReadingOut(BaseModel):
    neighborhood_id: int
    week_start:      date
    epi_year:        int
    epi_week:        int
    opi:             Optional[float] = None
    edi:             Optional[float] = None

    model_config = ConfigDict(from_attributes=True)


class OvitrapSeriesOut(BaseModel):
    neighborhood_id:   int
    neighborhood_name: str
    series:            list[OvitrapReadingOut]


# =============================================================================
# Areas — GET /bairros, /distritos
# =============================================================================

class NeighborhoodListOut(BaseModel):
    id:            int
    name:          str
    code:          Optional[str] = None
    district_id:   Optional[int] = None
    district_name: Optional[str] = None
    latitude:      Optional[float] = None
    longitude:     Optional[float] = None
    population:    Optional[int] = None      # 2010 Census


class DistrictListOut(BaseModel):
    id:               int
    name:             str
    neighborhood_ids: list[int]
    population:       Optional[int] = None


# =============================================================================
# Area history — GET /cidade/casos, /distritos/{id}/casos, /bairros/{id}/casos
# =============================================================================

class AreaWeekCasesOut(BaseModel):
    week_start:              date
    epi_year:                int
    epi_week:                int
    cases:                   int                  # total notified cases in the area
    neighborhoods_reporting: int
    mean_per_neighborhood:   float                # the paper's / model's unit
    incidence_per_100k:      Optional[float] = None   # cases per 100,000 residents (2010 population)


class AreaCasesOut(BaseModel):
    scope:      str                    # "city" | "district" | "neighborhood"
    area_id:    Optional[int] = None
    area_name:  str
    population: Optional[int] = None
    series:     list[AreaWeekCasesOut]


class AreaWeekOvitrapOut(BaseModel):
    week_start:              date
    epi_year:                int
    epi_week:                int
    opi:                     Optional[float] = None   # mean share of positive traps (0–1)
    edi:                     Optional[float] = None   # mean egg density index
    neighborhoods_reporting: int


class AreaOvitrapOut(BaseModel):
    scope:     str
    area_id:   Optional[int] = None
    area_name: str
    series:    list[AreaWeekOvitrapOut]


# =============================================================================
# Forecasts  — GET /predicao
# =============================================================================

class WeekOut(BaseModel):
    epi_year:   int
    epi_week:   int
    week_start: date          # Sunday


class ForecastPointOut(BaseModel):
    horizon:               int              # weeks after the as-of week
    week_start:            date
    epi_year:              int
    epi_week:              int
    predicted_cases:       float            # weekly cases in the area (city: all neighborhoods)
    lower_bound:           Optional[float] = None
    upper_bound:           Optional[float] = None
    mean_per_neighborhood: Optional[float] = None   # the model's own unit (city scope only)
    actual_cases:          Optional[int] = None     # observed cases that week, when already known


class RiskThresholdsOut(BaseModel):
    """Risk is relative to the area's own weekly history up to the as-of week."""
    moderate_from: float     # weekly cases above this percentile of history → moderate
    high_from:     float     # above this percentile → high
    percentiles:   list[int]
    history_weeks: int


class ForecastOut(BaseModel):
    """
    A forecast made with data observed up to `as_of`.
    lower/upper = mean ± 1 standard deviation across the model's repetitions
    (their disagreement, not a calibrated interval).
    """
    scope:         str              # "city" | "district" | "neighborhood"
    area_id:       Optional[int] = None
    area_name:     str
    input_type:    str              # "dengue" | "edi"
    lag:           int
    max_horizon:   int              # furthest week this configuration can forecast
    model_version: str
    method:        str              # "model" | "split"
    as_of:         WeekOut
    generated_at:  datetime
    in_sample:     bool = False     # True if a target week was in the model's training period
                                    # (the model saw that outcome; not a fair test)
    risk_level:    str              # "high" | "moderate" | "low"
    risk_source:   str = "observed" # what risk_level compares with the area's history:
                                    # "observed" = cases in the as-of week (the forecast is experimental),
                                    # "forecast" = the highest forecast week (configuration in
                                    # settings.risk_forecast_configs, i.e. validated by backtest)
    risk_thresholds: Optional[RiskThresholdsOut] = None
    series:        list[ForecastPointOut]


# =============================================================================
# Dashboard  — GET /dashboard
# Everything the main panel needs in one request
# =============================================================================

class MapBubbleOut(BaseModel):
    """One bubble per neighborhood on the map."""
    neighborhood_id:       int
    name:                  str
    latitude:              float
    longitude:             float
    total_cases_this_week: int
    predicted_next_week:   Optional[float] = None
    predicted_peak:        Optional[float] = None
    risk_level:            str            # see DashboardOut.risk_source


class AlertOut(BaseModel):
    """One card per neighborhood at moderate or high risk."""
    neighborhood_id: int
    name:            str
    risk_level:      str
    message:         str
    week_start:      date            # week the risk refers to: the as-of week (risk_source "observed")
                                     # or the forecast peak week ("forecast")


class DashboardOut(BaseModel):
    as_of:                     WeekOut
    model_version:             str
    input_type:                str
    lag:                       int
    total_cases_this_week:     int
    neighborhoods_on_alert:    int
    mean_predicted_next_weeks: float          # city total, mean over the forecast weeks
    in_sample:                 bool = False   # see ForecastOut.in_sample
    risk_source:               str = "observed"   # see ForecastOut.risk_source; same for every map bubble and alert
    city_forecast:             list[ForecastPointOut]
    alerts:                    list[AlertOut]
    map:                       list[MapBubbleOut]


# =============================================================================
# Auth  — POST /auth/token
# =============================================================================

class TokenOut(BaseModel):
    access_token: str
    token_type:   str = "bearer"


class UserOut(BaseModel):
    username: str
    role:     str        # "admin" | "user"


# =============================================================================
# Pre-computed results  — GET /resultados
# Served directly from the .mat file, no training required
# =============================================================================

class ModelMetricsOut(BaseModel):
    """Performance metrics for one model configuration."""
    model_index:  int
    input_type:   str        # "dengue" | "edi"
    lag_label:    str        # "1 past sample" | "3:1 past samples" etc.
    mean_rmse:    float
    std_err_rmse: float
    mean_r:       float
    std_err_r:    float
    risk_level:   str        # "high" | "moderate" | "low" based on RMSE


class TimeSeriesPointOut(BaseModel):
    """One data point in a predicted vs actual series."""
    week_start:      str     # ISO date string "2019-03-18"
    actual:          float
    predicted_mean:  float
    lower_bound:     float
    upper_bound:     float


class BestModelSeriesOut(BaseModel):
    """Full time series for one of the two best models."""
    model_index:  int
    input_type:   str
    lag_label:    str
    mean_r:       float
    mean_rmse:    float
    series:       list[TimeSeriesPointOut]


class ResultadosOut(BaseModel):
    """
    Full response for GET /resultados.
    Contains everything the frontend needs to populate:
        - model performance bar charts (metrics)
        - predicted vs actual line charts (best_models)
        - model accuracy gauge (best_r, best_rmse)
    """
    metrics:      list[ModelMetricsOut]     # all 10 models
    best_models:  list[BestModelSeriesOut]  # D→D best + O→D best
    best_r:       float                     # highest r across all models
    best_rmse:    float                     # lowest RMSE across all models
    test_period_start: str
    test_period_end:   str
    n_reps:       int                       # 30 — number of training repetitions