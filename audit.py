"""Audit the labelled competition table directly from the supplied ZIP."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        with archive.open("application_train.csv") as source:
            data = pd.read_csv(source)
    labels = data["TARGET"]
    missing = data.isna().mean().sort_values(ascending=False)
    audit = {
        "rows": len(data),
        "columns": len(data.columns),
        "target_counts": {str(k): int(v) for k, v in labels.value_counts().items()},
        "positive_rate": float(labels.mean()),
        "missing_target": int(labels.isna().sum()),
        "duplicate_application_ids": int(data["SK_ID_CURR"].duplicated().sum()),
        "categorical_columns": len(data.select_dtypes(include=["object", "string"]).columns),
        "top_missing_fractions": missing.head(10).to_dict(),
        "days_employed_sentinel_count": int(data["DAYS_EMPLOYED"].eq(365243).sum()),
    }
    output = Path(__file__).parent / "outputs" / "data_audit.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
