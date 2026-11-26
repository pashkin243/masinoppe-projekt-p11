"""Download 2022+ Metsaregister polygons with valid primary-layer composition.

A stand is retained when either its ``rinne_kood == '1'`` or ``rinne_kood ==
'-'`` composition shares sum to 100. Geometry is requested in EPSG:3301 and
serialized as compact GeoJSON in the output CSV's ``geometry`` column.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS


URL = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
COMPOSITION = PATHS.intermediate / "Metsaregister_Eraldise_Koosseisud.csv"
OUTPUT = PATHS.intermediate / "Metsaregister_Eraldised_2022_valid_polygons.csv"
DEFAULT_CQL_FILTER = "invent_kp >= '2022-01-01T00:00:00Z'"


def fingerprint(properties: dict) -> str:
    value = json.dumps(properties, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def save_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def valid_stand_ids(source: Path, chunksize: int) -> set[str]:
    """Return IDs whose layer 1 or - species shares add up to 100."""
    sums = {}
    for chunk in pd.read_csv(
        source,
        usecols=["eraldis_id", "rinne_kood", "puuliik_kood", "osakaal"],
        dtype={"eraldis_id": "string", "rinne_kood": "string", "puuliik_kood": "string"},
        chunksize=chunksize,
    ):
        chunk = chunk.loc[
            chunk["rinne_kood"].isin(["1", "-"])
            & chunk["puuliik_kood"].notna()
            & chunk["osakaal"].notna()
        ].copy()
        chunk["eraldis_id"] = chunk["eraldis_id"].str.strip().str.replace(
            r"\.0+$", "", regex=True
        )
        grouped = chunk.groupby(["eraldis_id", "rinne_kood"])["osakaal"].sum()
        for key, share in grouped.items():
            sums[key] = sums.get(key, 0) + share
    return {stand_id for (stand_id, _), share in sums.items() if share == 100}


def ids_hash(ids: set[str]) -> str:
    digest = hashlib.sha256()
    for stand_id in sorted(ids):
        digest.update(stand_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def request(session: requests.Session, params: dict) -> requests.Response:
    """Request WFS data with millisecond Retry-After handling and 5xx backoff."""
    for attempt in range(6):
        response = session.get(URL, params=params, timeout=300)
        if response.status_code == 429:
            retry_after_ms = float(response.headers.get("Retry-After", "1000"))
            delay = retry_after_ms / 1000 + random.uniform(0, 1)
        elif 500 <= response.status_code < 600 and attempt < 5:
            delay = 2**attempt + random.uniform(0, 1)
        else:
            response.raise_for_status()
            return response
        response.close()
        if attempt == 5:
            response.raise_for_status()
        time.sleep(delay)
    raise RuntimeError("Unreachable retry state")


def get_total(session: requests.Session, params: dict) -> int | None:
    response = request(session, {**params, "resultType": "hits"})
    matched = ET.fromstring(response.content).get("numberMatched")
    return int(matched) if matched and matched.isdigit() else None


def download(
    output: Path,
    composition: Path,
    page_size: int = 1000,
    chunksize: int = 250000,
    cql_filter: str = DEFAULT_CQL_FILTER,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    state_path = output.with_suffix(output.suffix + ".state.json")
    valid_ids = valid_stand_ids(composition, chunksize)
    composition_hash = ids_hash(valid_ids)

    if output.exists():
        print(f"Output already exists; left unchanged: {output}")
        return
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not temporary.exists() or temporary.stat().st_size < state["bytes"]:
            raise ValueError("CSV is missing or shorter than checkpoint; files left unchanged")
    else:
        state = {"source_rows": 0, "output_rows": 0, "bytes": 0, "fields": None}
    if state["source_rows"] and (
        state.get("cql_filter") != cql_filter
        or state.get("valid_ids_hash") != composition_hash
    ):
        raise ValueError("Saved download uses a different filter or composition file")
    state["cql_filter"] = cql_filter
    state["valid_ids_hash"] = composition_hash

    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": "metsaregister:eraldis",
        "srsName": "EPSG:3301",
        "outputFormat": "application/json",
        "count": page_size,
    }
    if cql_filter:
        params["CQL_FILTER"] = cql_filter

    with requests.Session() as session:
        total = get_total(session, params)
        if total is not None and state["source_rows"] > total:
            raise ValueError("Saved source row count exceeds server total")
        if state.get("total") is not None and total != state["total"]:
            raise ValueError("Server row count changed since checkpoint")
        state["total"] = total

        def fetch(offset: int, count: int) -> list:
            response = request(session, {**params, "startIndex": offset, "count": count})
            features = response.json().get("features")
            if not isinstance(features, list):
                raise ValueError("WFS response does not contain a features list")
            for feature in features:
                properties = feature["properties"]
                if "geometry" in properties:
                    raise ValueError("Geometry column conflicts with a WFS property")
                geometry = feature.get("geometry")
                properties["geometry"] = (
                    json.dumps(geometry, ensure_ascii=False, separators=(",", ":"))
                    if geometry is not None else ""
                )
            return features

        if state["source_rows"]:
            boundary = fetch(state["source_rows"] - 1, 1)
            if len(boundary) != 1 or fingerprint(boundary[0]["properties"]) != state.get("last_source"):
                raise ValueError("Cannot verify resume position; files left unchanged")

        if not temporary.exists():
            temporary.touch(exist_ok=False)
        with temporary.open("r+b") as stream:
            stream.truncate(state["bytes"])
            stream.seek(state["bytes"])
            while total is None or state["source_rows"] < total:
                features = fetch(state["source_rows"], page_size)
                if not features:
                    if total is not None and state["source_rows"] != total:
                        raise ValueError("WFS ended before the expected row count")
                    break
                fields = state["fields"] or list(features[0]["properties"])
                if any(set(fields) != set(feature["properties"]) for feature in features):
                    raise ValueError("WFS CSV columns changed")
                selected = [
                    feature["properties"] for feature in features
                    if str(feature["properties"].get("id", "")).strip() in valid_ids
                ]
                buffer = io.StringIO(newline="")
                writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="raise")
                if state["bytes"] == 0:
                    writer.writeheader()
                writer.writerows(selected)
                payload = buffer.getvalue().encode("utf-8-sig" if state["bytes"] == 0 else "utf-8")
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                state.update(
                    source_rows=state["source_rows"] + len(features),
                    output_rows=state["output_rows"] + len(selected),
                    bytes=stream.tell(),
                    fields=fields,
                    last_source=fingerprint(features[-1]["properties"]),
                )
                save_state(state_path, state)
                target = f" / {total}" if total is not None else ""
                print(
                    f"Read {state['source_rows']}{target}; saved {state['output_rows']} valid stands",
                    flush=True,
                )
        if not state["output_rows"]:
            raise ValueError("No valid stands matched the WFS response")
    temporary.rename(output)
    state_path.unlink()
    print(f"Saved {state['output_rows']} rows to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--composition", type=Path, default=COMPOSITION)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--cql-filter", default=DEFAULT_CQL_FILTER)
    args = parser.parse_args()
    if args.page_size < 1 or args.chunksize < 1:
        parser.error("--page-size and --chunksize must be positive")
    download(args.output, args.composition, args.page_size, args.chunksize, args.cql_filter)


if __name__ == "__main__":
    main()
