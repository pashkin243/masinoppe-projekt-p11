"""Download stand attributes to CSV; optionally include GeoJSON geometry in EPSG:3301."""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS

URL = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
OUTPUT = str(PATHS.intermediate / "Metsaregister_Eraldised.csv")
DEFAULT_CQL_FILTER = ""


def attribute_names(session: requests.Session) -> list:
    """Discover non-spatial properties so geometry is excluded on the server."""
    response = session.get(URL, params={
        "service": "WFS", "version": "2.0.0", "request": "DescribeFeatureType",
        "typeNames": "metsaregister:eraldis",
    }, timeout=300)
    response.raise_for_status()
    namespaces = dict(
        entry for _, entry in ET.iterparse(io.BytesIO(response.content), events=("start-ns",))
    )
    schema = ET.fromstring(response.content)
    xsd = {"xsd": "http://www.w3.org/2001/XMLSchema"}
    declaration = schema.find("xsd:element[@name='eraldis']", xsd)
    if declaration is None:
        raise ValueError("DescribeFeatureType has no eraldis declaration")
    type_name = declaration.get("type", "").split(":")[-1]
    feature_type = next((
        element for element in schema.findall("xsd:complexType", xsd)
        if element.get("name") == type_name
    ), None)
    if feature_type is None:
        raise ValueError("Cannot find eraldis property definitions")
    fields = []
    for element in feature_type.findall(".//xsd:sequence/xsd:element", xsd):
        name = element.get("name")
        prefix = element.get("type", "").partition(":")[0]
        if name and not namespaces.get(prefix, "").startswith("http://www.opengis.net/gml"):
            fields.append(name)
    if not fields:
        raise ValueError("No stand attributes found in DescribeFeatureType")
    return fields


def save_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def fingerprint(properties: dict) -> str:
    value = json.dumps(properties, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def recover_legacy_csv(path: Path) -> dict:
    """Adopt a CSV created before checkpoints were introduced, without rewriting it."""
    size = path.stat().st_size
    if size == 0:
        return {"rows": 0, "bytes": 0, "fields": None}
    with path.open("rb") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            raise ValueError(f"Incomplete final CSV row in {path}; file left unchanged")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        fields = next(reader)
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Invalid CSV header; file left unchanged")
        rows = 0
        for row in reader:
            if len(row) != len(fields):
                raise ValueError("Invalid CSV row; file left unchanged")
            rows += 1
    return {"rows": rows, "bytes": size, "fields": fields}


def download(
    output: Path, page_size: int = 10000, cql_filter: str = DEFAULT_CQL_FILTER,
    include_geometry: bool = False,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    state_path = output.with_suffix(output.suffix + ".state.json")
    if output.exists():
        print(f"Output already exists; left unchanged: {output}")
        return
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not temporary.exists() or temporary.stat().st_size < state["bytes"]:
            raise ValueError("CSV is missing or shorter than checkpoint; files left unchanged")
    else:
        state = (
            recover_legacy_csv(temporary)
            if temporary.exists()
            else {"rows": 0, "bytes": 0, "fields": None}
        )
    if state["rows"] and state.get("cql_filter", "") != cql_filter:
        raise ValueError(
            "Saved download uses a different filter. Use the original --cql-filter "
            "or choose a new --output path. Files left unchanged."
        )
    if state.get("fields"):
        saved_geometry = state.get("include_geometry", "geometry" in state["fields"])
        if saved_geometry != include_geometry:
            raise ValueError(
                "Saved download uses a different geometry mode. Resume with "
                "--include-geometry for an old geometry download, or choose a new "
                "--output path for attributes only. Files left unchanged."
            )
    state["cql_filter"] = cql_filter
    state["include_geometry"] = include_geometry
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": "metsaregister:eraldis",
        "srsName": "EPSG:3301",
        "outputFormat": "application/json",
        "count": page_size,
        "startIndex": state["rows"],
    }
    if cql_filter:
        params["CQL_FILTER"] = cql_filter
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        hits = {k: v for k, v in params.items() if k not in ("outputFormat", "count", "startIndex")}
        response = session.get(URL, params={**hits, "resultType": "hits"}, timeout=300)
        response.raise_for_status()
        matched = ET.fromstring(response.content).get("numberMatched")
        total = int(matched) if matched and matched.isdigit() else None
        if total is not None and state["rows"] > total:
            raise ValueError("Saved row count exceeds server total; files left unchanged")
        if state.get("total") is not None and total != state["total"]:
            raise ValueError("Server row count changed since checkpoint; files left unchanged")
        state["total"] = total
        if not include_geometry:
            fields = attribute_names(session)
            projected_fields = set(fields)
            if state.get("fields") and projected_fields != set(state["fields"]):
                raise ValueError("WFS attribute schema changed; files left unchanged")
            params["propertyName"] = ",".join(fields)

        def fetch(offset: int, count: int) -> list:
            response = session.get(
                URL, params={**params, "startIndex": offset, "count": count}, timeout=300
            )
            response.raise_for_status()
            features = response.json().get("features")
            if not isinstance(features, list):
                raise ValueError("WFS response does not contain a features list")
            for feature in features:
                if not include_geometry:
                    if feature.get("geometry") is not None:
                        raise ValueError("WFS returned geometry despite attribute-only projection")
                    if feature["properties"].keys() != projected_fields:
                        raise ValueError("WFS did not return the requested attribute columns")
                    continue
                properties = feature["properties"]
                if "geometry" in properties:
                    raise ValueError("Geometry column conflicts with a WFS property")
                geometry = feature.get("geometry")
                properties["geometry"] = (
                    json.dumps(geometry, ensure_ascii=False, separators=(",", ":"))
                    if geometry is not None else ""
                )
            return features

        if state["rows"]:
            boundary = fetch(state["rows"] - 1, 1)
            if len(boundary) != 1:
                raise ValueError("Cannot verify resume position; files left unchanged")
            last = boundary[0]["properties"]
            if state.get("last_row"):
                matches = fingerprint(last) == state["last_row"]
            else:
                # Old CSVs have no checkpoint; compare the last row with the server.
                with temporary.open(encoding="utf-8-sig", newline="") as existing:
                    for saved_row in csv.DictReader(existing):
                        pass
                matches = saved_row == {
                    key: "" if value is None else str(value) for key, value in last.items()
                }
            if not matches:
                raise ValueError("Resume boundary changed; files left unchanged")
            state["last_row"] = fingerprint(last)

        def progress() -> None:
            percentage = f" ({100 * state['rows'] / total:.2f}%)" if total else ""
            target = f" / {total}" if total is not None else ""
            print(f"Downloaded {state['rows']}{target} rows{percentage}", flush=True)

        progress()
        if not temporary.exists():
            temporary.touch(exist_ok=False)
        save_state(state_path, state)
        with temporary.open("r+b") as stream:
            # Discard only an uncommitted page left by an interrupted write.
            stream.truncate(state["bytes"])
            stream.seek(state["bytes"])
            while total is None or state["rows"] < total:
                features = fetch(state["rows"], page_size)
                if not features:
                    if total is not None and state["rows"] != total:
                        raise ValueError("WFS ended before the expected row count")
                    break
                # Old checkpoints used a full GeoJSON hash; check it once on resume.
                if state.get("last_page") and state.get("last_page_format") != "csv-v1":
                    legacy_hash = hashlib.sha256(
                        json.dumps(features, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                    if legacy_hash == state["last_page"]:
                        raise ValueError("WFS repeated the previous page; download stopped")
                if total is not None and state["rows"] + len(features) > total:
                    raise ValueError("WFS returned more rows than expected")
                fields = state["fields"] or list(features[0]["properties"])
                buffer = io.StringIO(newline="")
                field_names = set(fields)
                # Schema is checked below; avoid DictWriter's redundant per-row set check.
                writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
                if state["bytes"] == 0:
                    writer.writeheader()
                header_bytes = len(buffer.getvalue().encode("utf-8-sig")) if state["bytes"] == 0 else 0
                for feature in features:
                    if feature["properties"].keys() != field_names:
                        raise ValueError("WFS CSV columns changed")
                    writer.writerow(feature["properties"])
                payload = buffer.getvalue().encode(
                    "utf-8-sig" if state["bytes"] == 0 else "utf-8"
                )
                # Hash already-serialized CSV rows, excluding the first-page header/BOM.
                page_hash = hashlib.sha256(memoryview(payload)[header_bytes:]).hexdigest()
                if state.get("last_page_format") == "csv-v1" and page_hash == state.get("last_page"):
                    raise ValueError("WFS repeated the previous page; download stopped")
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                state.update(
                    rows=state["rows"] + len(features),
                    bytes=stream.tell(),
                    fields=fields,
                    last_row=fingerprint(features[-1]["properties"]),
                    last_page=page_hash,
                    last_page_format="csv-v1",
                )
                save_state(state_path, state)
                progress()
        if not state["rows"]:
            raise ValueError("WFS returned no records; output was not replaced")
    temporary.rename(output)
    print(f"Saved {state['rows']} rows to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT), help="Output CSV path")
    parser.add_argument("--page-size", type=int, default=10000)
    parser.add_argument("--cql-filter", default=DEFAULT_CQL_FILTER, help="Optional WFS CQL filter")
    parser.add_argument("--include-geometry", action="store_true", help="Include GeoJSON geometry in EPSG:3301")
    args = parser.parse_args()
    if args.page_size < 1:
        parser.error("--page-size must be positive")
    download(args.output, args.page_size, args.cql_filter, args.include_geometry)


if __name__ == "__main__":
    main()
