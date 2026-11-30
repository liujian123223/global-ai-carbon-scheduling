#!/usr/bin/env python3
"""Build 2026-2030 carbon scenarios using 2023-2024 hourly reference profiles.

Run from dataset/: python generate_carbon_reference_years.py
Use --dry-run to validate inputs without creating output directories.
The existing EM-CPNDCNZ and all downloaded files are read-only inputs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


POLICIES = ("CP", "NDC", "NZ")
TARGET_YEARS = tuple(range(2026, 2031))
ANNUAL_START = 2017
COUNTRY_FOLDERS = {"United_Kingdom": "Great Britain"}
AUSTRALIA_MISSING_2023 = {
    "2023-10-04T10:00:00+00:00",
    "2023-12-16T11:00:00+00:00",
    "2023-12-29T11:00:00+00:00",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hourly_index(year: int, drop_leap_day: bool = False) -> pd.DatetimeIndex:
    index = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left", tz="UTC"
    )
    if drop_leap_day:
        index = index[~((index.month == 2) & (index.day == 29))]
    return index


def read_annual_targets(path: Path) -> dict:
    # Parse literal tables without executing the input Python file.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    wanted = {f"CF_{policy}_electricity_map": policy for policy in POLICIES}
    tables = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name) and name.id in wanted:
                    tables[wanted[name.id]] = ast.literal_eval(node.value)
    if set(tables) != set(POLICIES):
        raise ValueError(f"Missing annual policy tables in {path}")
    countries = set(tables["CP"])
    if len(countries) != 24:
        raise ValueError(f"Expected 24 countries, found {len(countries)}")
    for policy, table in tables.items():
        if set(table) != countries:
            raise ValueError(f"Country mismatch in {policy}")
        for country, values in table.items():
            for year in TARGET_YEARS:
                value = float(values[year - ANNUAL_START])
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid annual target: {country} {policy} {year}")
    return tables


def prepare_profile(dataset: Path, country: str, base_year: int) -> dict:
    folder = COUNTRY_FOLDERS.get(country, country)
    files = sorted((dataset / "EM-download" / folder).glob(f"*-{base_year}-hourly.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one source CSV: {country} {base_year}; found {len(files)}")
    source = files[0]
    frame = pd.read_csv(source)
    columns = list(frame.columns)
    time_column = next(c for c in columns if "datetime" in c.lower())
    direct = next(c for c in columns if "carbon intensity" in c.lower() and "direct" in c.lower())
    lifecycle = next(c for c in columns if "carbon intensity" in c.lower() and "life cycle" in c.lower())
    for column in (direct, lifecycle):
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid carbon intensities in {source}: {column}")
        frame[column] = values
    times = pd.DatetimeIndex(pd.to_datetime(frame[time_column], utc=True, errors="raise"))
    expected = hourly_index(base_year)
    if times.has_duplicates or not times.isin(expected).all():
        raise ValueError(f"Duplicate, non-hourly, or out-of-year timestamps in {source}")
    frame.index = times
    frame = frame.sort_index()
    missing = expected.difference(times)
    missing_strings = [t.isoformat() for t in missing]
    if len(missing) and not (
        country == "Australia" and base_year == 2023
        and set(missing_strings).issubset(AUSTRALIA_MISSING_2023)
    ):
        raise ValueError(f"Unexpected missing hours in {source}: {missing_strings}")
    # Forward-fill only absent timestamps, never silently fill existing invalid cells.
    frame = frame.reindex(expected, method="ffill")
    leap = (frame.index.month == 2) & (frame.index.day == 29)
    removed = int(leap.sum())
    frame = frame.loc[~leap].copy()
    if len(frame) != 8760 or not np.isfinite(frame[[direct, lifecycle]].to_numpy(float)).all():
        raise ValueError(f"Incomplete cleaned profile in {source}")
    mean = float(frame[direct].mean())
    if mean <= 0:
        raise ValueError(f"Non-positive direct mean in {source}")
    frame[time_column] = frame.index.strftime("%Y-%m-%dT%H:%M:%S.000000")
    return {
        "frame": frame, "columns": columns, "time_column": time_column,
        "direct": direct, "lifecycle": lifecycle, "mean": mean,
        "source": source, "folder": folder,
        "audit": {
            "country": country, "source_file": str(source.relative_to(dataset)),
            "source_sha256": sha256(source), "original_hours": len(times),
            "forward_filled_utc_hours": missing_strings,
            "removed_feb29_hours": removed, "cleaned_hours": len(frame),
            "cleaned_direct_mean_gco2eq_per_kwh": mean,
        },
    }


def make_future(profile: dict, base_year: int, policy: str, year: int, target: float):
    frame = profile["frame"].copy()
    index = hourly_index(year, drop_leap_day=True)
    source_keys = profile["frame"].index.strftime("%m-%d-%H")
    if not np.array_equal(source_keys, index.strftime("%m-%d-%H")):
        raise ValueError("Source and target month/day/hour alignment failed")
    factor = target / profile["mean"]
    for column in (profile["direct"], profile["lifecycle"]):
        frame[column] = frame[column].to_numpy(float) * factor
    frame[profile["time_column"]] = index.strftime("%Y-%m-%dT%H:%M:%S.000000")
    frame["Data source"] = (
        f"Electricity Maps {base_year} historical hourly data; "
        "annual targets unchanged from EM-CPNDCNZ/Factors-new.py"
    )
    frame["Data estimated"] = True
    frame["Data estimation method"] = (
        f"{base_year} hourly shape scaled to {policy} {year} direct annual mean "
        f"{target:.17g} gCO2eq/kWh; missing hours forward-filled from previous hour; "
        "29 February removed before normalization; all target years use 8760 hours; "
        "life-cycle scaled by the same factor; CFE and RE retain historical values"
    )
    values = frame[profile["direct"]].to_numpy(float)
    if not np.isfinite(values).all() or not np.isclose(values.mean(), target, rtol=1e-12, atol=1e-10):
        raise ValueError(f"Annual-mean validation failed: {policy} {year}")
    suffix = f"-{base_year}-hourly.csv"
    filename = profile["source"].name[:-len(suffix)] + f"-{policy}-{year}-hourly.csv"
    return frame[profile["columns"]], filename, factor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("."), help="Dataset directory (default: current directory)")
    parser.add_argument("--base-years", nargs="+", type=int, choices=(2023, 2024), default=[2023, 2024])
    parser.add_argument("--dry-run", action="store_true", help="Validate all inputs and transformations; write nothing")
    args = parser.parse_args()
    dataset = args.dataset_dir.resolve()
    factors = dataset / "EM-CPNDCNZ" / "Factors-new.py"
    tables = read_annual_targets(factors)
    years = list(dict.fromkeys(args.base_years))
    # Fail before writing anything if any requested output already exists.
    for base in years:
        output = dataset / f"EM-CPNDCNZ-{base}"
        if output.exists() and not args.dry_run:
            raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")
    prepared = {}
    for base in years:
        prepared[base] = [prepare_profile(dataset, country, base) for country in tables["CP"]]
        filled = sum(len(p["audit"]["forward_filled_utc_hours"]) for p in prepared[base])
        removed = sum(p["audit"]["removed_feb29_hours"] for p in prepared[base])
        print(f"Validated {base}: 24 countries, 8760 hours each; filled={filled}, removed Feb29={removed}", flush=True)
    for base in years:
        output = dataset / f"EM-CPNDCNZ-{base}"
        manifest = {
            "reference_year": base, "target_years": list(TARGET_YEARS),
            "annual_targets_source": "EM-CPNDCNZ/Factors-new.py",
            "annual_targets_sha256": sha256(factors),
            "formula": "future_direct = cleaned_historical_direct / cleaned_historical_direct.mean() * unchanged_future_annual_target",
            "calendar": "UTC month/day/hour mapping; remove Feb29; 8760 hours",
            "auxiliary_columns": "Life cycle uses direct scaling factor; CFE/RE copied, not future predictions.",
            "profiles": [p["audit"] for p in prepared[base]], "outputs": [],
        }
        if not args.dry_run:
            output.mkdir()
            shutil.copy2(factors, output / factors.name)
        for profile in prepared[base]:
            country = profile["audit"]["country"]
            if not args.dry_run:
                (output / profile["folder"]).mkdir()
            for policy in POLICIES:
                for year in TARGET_YEARS:
                    target = float(tables[policy][country][year - ANNUAL_START])
                    frame, filename, factor = make_future(profile, base, policy, year, target)
                    relative = Path(profile["folder"]) / filename
                    if not args.dry_run:
                        frame.to_csv(output / relative, index=False, encoding="utf-8", float_format="%.17g")
                    manifest["outputs"].append({"file": relative.as_posix(), "annual_direct_target": target, "scale_factor": factor})
            if not args.dry_run:
                print(f"Written {base}: {country} (15 CSVs)", flush=True)
        if not args.dry_run:
            (output / "generation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        action = "Dry run passed" if args.dry_run else "Completed"
        print(f"{action}: {output.name}; {len(manifest['outputs'])} CSVs", flush=True)


if __name__ == "__main__":
    main()
