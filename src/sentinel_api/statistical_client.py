"""Sentinel Hub Statistical API client shared by scripts/download_sentinel2_10day_statistical.py and
scripts/download_sentinel2_daily_statistical.py. Canonicalized to scripts/download_sentinel2_daily_statistical.py's implementation,
which is a strict superset of scripts/download_sentinel2_10day_statistical.py's earlier version:
handles HTTP 500/504 in addition to 502/503, accepts list-valued filters
(scripts/download_sentinel2_10day_statistical.py only ever passed single values, which still work
here via `normalize_filter_to_list`), and wraps stat lookups in `safe_get_stats`.

The EVALSCRIPT string (and therefore the exact band/index formulas, e.g. the
NDRE calculation) is NOT part of this shared module - it stays inline in each
script since scripts/download_pixel_stack.py's and scripts/download_sentinel2_daily_statistical.py's
EVALSCRIPTs genuinely compute NDRE differently (B08 vs B8A in the formula).
That discrepancy is preserved as-is, not merged away - see EXPERIMENTS.md.
"""

import time
import random
import os
import warnings
from copy import deepcopy
import requests
import re

from sentinelhub import SentinelHubStatistical
from sentinelhub.exceptions import SHRateLimitWarning

DEFAULT_BAND_NAMES = [
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"
]
DEFAULT_INDEX_NAMES = ["NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE"]


COOLDOWN_SECONDS = 60      # how long a rate-limited credential rests (tune from your logs)
MAX_RETRY_AFTER = 300      # cap if the server sends a Retry-After header

_blocked_until = {}        # client_id -> time.monotonic() when it may be used again
_disabled = set()   

_STATUS_RE = re.compile(
    r"\b(?:HTTP(?:\s+status)?(?:\s+code)?|status(?:\s+code)?)\W{0,3}(\d{3})\b", re.I
)


class NoCredentialsLeft(RuntimeError):
    """Every credential is disabled (bad or out of quota)."""

def _response_of(exc):
    """Return the requests.Response attached to an exception (or its cause), if any."""
    for holder in (
        exc,
        getattr(exc, "request_exception", None),
        getattr(exc, "__cause__", None),
        getattr(exc, "__context__", None),
    ):
        resp = getattr(holder, "response", None)
        if resp is not None:          # not "if resp": a Response is falsy on 4xx/5xx
            return resp
    return None


def _status_code(exc):
    """HTTP status of a failed request, or None if it cannot be determined."""
    resp = _response_of(exc)
    if resp is not None and getattr(resp, "status_code", None):
        return int(resp.status_code)
    match = _STATUS_RE.search(str(exc))   # fallback, anchored to "HTTP"/"status", not bare digits
    return int(match.group(1)) if match else None

def _retry_after(exc):
    """Seconds the server asked us to wait, or None."""
    resp = _response_of(exc)
    value = resp.headers.get("Retry-After") if resp is not None else None
    try:
        return min(float(value), MAX_RETRY_AFTER) if value is not None else None
    except ValueError:
        return None


def _classify_error(exc):
    """Return: rate_limit | bad_credentials | token_expired | server | quota | fatal."""
    txt = str(exc)
    status = _status_code(exc)

    if (isinstance(exc, SHRateLimitWarning) or status == 429
            or "Too Many Requests" in txt or "RATE_LIMIT_EXCEEDED" in txt):
        return "rate_limit"
    
    if status == 403 and ("ACCESS_INSUFFICIENT_PROCESSING_UNITS" in txt or "Insufficient processing units" in txt):
        return "quota"
    
    if "unauthorized_client" in txt or "Invalid client or Invalid client credentials" in txt:
        return "bad_credentials"

    if status == 401 or "AccessToken signature expired" in txt or "Unauthorized" in txt:
        return "token_expired"

    if status is not None and status >= 500:
        return "server"
    
    if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
        return "server"
    
    if status is None and any(s in txt for s in ("Bad Gateway", "Service Unavailable", "Gateway Timeout")):
        return "server"

    return "fatal"      # e.g. 400 bad geometry or evalscript: retrying will not help

def _with_credential(config, pair):
    config = deepcopy(config)
    config.sh_client_id, config.sh_client_secret = pair
    return config

def _pick_credential(credentials, current_id):
    """Stay on the current credential while it is free, else move to a free one.
    If all are cooling down, wait for the earliest. Return None if none are usable."""
    usable = [p for p in credentials if p[0] not in _disabled]
    if not usable:
        return None

    now = time.monotonic()
    free = [p for p in usable if _blocked_until.get(p[0], 0) <= now]
    if free:
        for pair in free:
            if pair[0] == current_id:
                return pair
        return free[0]

    soonest = min(usable, key=lambda p: _blocked_until.get(p[0], 0))
    wait = max(_blocked_until[soonest[0]] - now, 0) + random.uniform(0, 1)
    print(f"All credentials cooling down, waiting {wait:.0f} s", flush=True)
    time.sleep(wait)
    return soonest


def normalize_filter_to_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def apply_filters(gdf, subregion, split, subregion_col="subregion", split_col="dataset_split"):
    subregions = normalize_filter_to_list(subregion)
    splits = normalize_filter_to_list(split)

    if subregions is not None:
        gdf = gdf[gdf[subregion_col].isin(subregions)].copy()

    if splits is not None:
        gdf = gdf[gdf[split_col].isin(splits)].copy()

    return gdf

def make_request(geom, config, evalscript, time_range, aggregation_interval, data_collection,
                  maxcc=0.3, resolution=(10, 10)):
    start, end = time_range

    return SentinelHubStatistical(
        aggregation=SentinelHubStatistical.aggregation(
            evalscript=evalscript,
            time_interval=(start, end),
            aggregation_interval=aggregation_interval,
            resolution=resolution
        ),
        input_data=[
            SentinelHubStatistical.input_data(
                data_collection=data_collection,
                maxcc=maxcc
            )
        ],
        geometry=geom,
        config=config,
        calculations={
            "default": {
                "statistics": {
                    "default": {
                        "percentiles": {
                            "k": [50]
                        }
                    }
                }
            }
        }
    )


def _credential_pool(config):
    """Use the current pair plus up to three optional .env credential pairs."""
    primary = (os.environ.get("CDSE_CLIENT_ID"), os.environ.get("CDSE_CLIENT_SECRET"))
    current = (config.sh_client_id, config.sh_client_secret)
    pairs = [primary if all(primary) else current]
    for number in range(2, 5):
        pair = (os.environ.get(f"CDSE_CLIENT_ID_{number}"),
                os.environ.get(f"CDSE_CLIENT_SECRET_{number}"))
        if any(pair) and not all(pair):
            raise ValueError(f"Both CDSE_CLIENT_ID_{number} and CDSE_CLIENT_SECRET_{number} are required")
        if all(pair) and pair not in pairs:
            pairs.append(pair)
    if current not in pairs:
        pairs = [current] + pairs
    return pairs[:4]


def request_with_retry(row_id, geom, config, evalscript, time_range, aggregation_interval,
                       data_collection, refresh_config_fn, max_retries=12, maxcc=0.3):
    """Request statistics for one object.

    Rate-limited credentials rest for a cooldown that is remembered across objects.
    Invalid credentials are disabled. Returns (data or None, config), where the
    returned config keeps the active credential for the next object.
    """
    credentials = _credential_pool(config)

    for attempt in range(1, max_retries + 1):
        pair = _pick_credential(credentials, config.sh_client_id)
        if pair is None:
            raise NoCredentialsLeft("all credentials disabled")

        if pair[0] != config.sh_client_id:
            old_no = next(i for i, p in enumerate(credentials) if p[0] == config.sh_client_id) + 1
            new_no = credentials.index(pair) + 1
            print(f"[CREDENTIAL SWITCH] {old_no} -> {new_no}/{len(credentials)} "
                  f"for object {row_id} (attempt {attempt}/{max_retries})", flush=True)
            config = _with_credential(config, pair)

        try:
            request = make_request(geom, config, evalscript, time_range, aggregation_interval,
                                   data_collection, maxcc=maxcc)
            # Turn the SDK's internal 429 wait-and-retry into an exception,
            # so the credential logic runs immediately.
            with warnings.catch_warnings():
                warnings.simplefilter("error", SHRateLimitWarning)
                data = request.get_data()
            return data, config

        except Exception as e:
            kind = _classify_error(e)
            client_id = config.sh_client_id

            if kind == "rate_limit":
                wait = _retry_after(e) or COOLDOWN_SECONDS
                _blocked_until[client_id] = time.monotonic() + wait
                no = next(i for i, p in enumerate(credentials) if p[0] == client_id) + 1
                print(f"[RATE LIMIT] Credential {no} rests {wait:.0f} s "
                      f"(object {row_id}, attempt {attempt}/{max_retries})", flush=True)
                continue

            if kind == "bad_credentials":
                _disabled.add(client_id)
                print(f"Credential rejected by server, disabled (object {row_id}): {e}", flush=True)
                continue

            if kind == "quota":
                _disabled.add(client_id)
                no = next(i for i, p in enumerate(credentials) if p[0] == client_id) + 1
                print(f"[QUOTA EXHAUSTED] Credential {no} disabled for this run "
                        f"(object {row_id})", flush=True)
                continue

            if kind == "token_expired":
                print(f"Token expired for object {row_id}, refreshing ({attempt}/{max_retries})")
                active_pair = (config.sh_client_id, config.sh_client_secret)
                config = _with_credential(refresh_config_fn(), active_pair)
                time.sleep(min(2 * attempt, 20))
                continue

            if kind == "server":
                wait = min((2 ** attempt) + random.uniform(0, 2), 90)
                print(f"Temporary server/network error for object {row_id} "
                      f"(status {_status_code(e)}), waiting {wait:.1f} s ({attempt}/{max_retries})")
                time.sleep(wait)
                continue

            print(f"Error for object {row_id} (status {_status_code(e)}): {e}")
            return None, config

    print(f"Error for object {row_id}: max retry count reached")
    return None, config

def get_stat_mean_and_median(stats_dict):
    mean_val = stats_dict.get("mean")
    median_val = stats_dict.get("percentiles", {}).get("50.0")
    return mean_val, median_val


def safe_get_stats(stats_container, band_name):
    try:
        return stats_container[band_name]["stats"]
    except Exception:
        return {}


def parse_stats(data, row, band_names=None, index_names=None):
    band_names = band_names or DEFAULT_BAND_NAMES
    index_names = index_names or DEFAULT_INDEX_NAMES

    out = []

    if not data or "data" not in data[0]:
        return out

    for interval in data[0]["data"]:
        outputs = interval.get("outputs", {})

        if "bands" not in outputs or "indices" not in outputs:
            continue

        band_stats = outputs["bands"]["bands"]
        idx_stats = outputs["indices"]["bands"]

        row_out = {
            "id": row["id"],
            "date_from": interval["interval"]["from"],
            "date_to": interval["interval"]["to"],
        }

        for i, name in enumerate(band_names):
            mean_val, median_val = get_stat_mean_and_median(safe_get_stats(band_stats, f"B{i}"))
            row_out[f"{name}_mean"] = mean_val
            row_out[f"{name}_median"] = median_val

        for i, name in enumerate(index_names):
            mean_val, median_val = get_stat_mean_and_median(safe_get_stats(idx_stats, f"B{i}"))
            row_out[f"{name}_mean"] = mean_val
            row_out[f"{name}_median"] = median_val

        row_out["target"] = row.get("target")
        row_out["split"] = row.get("dataset_split")
        row_out["subregion"] = row.get("subregion")

        out.append(row_out)

    return out
