"""Check both the application result and the exact three-pass range CSV."""

import csv
import math
import pathlib
import subprocess
import sys


def main():
    output = pathlib.Path(sys.argv[2])
    output.unlink(missing_ok=True)
    result = subprocess.run(
        [sys.argv[1]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    if "range-replay: no gpu" in result.stdout:
        return 0
    if "range-replay: result ok calls=3 host=1 value=16" not in result.stdout:
        raise RuntimeError("application did not observe one complete range execution")
    with output.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [
            "Range_Id", "Range_Dispatch", "Agent_Id", "Dispatch_Id",
            "Replay_Pass", "Counter_Name", "Counter_Value",
        ]:
            raise RuntimeError("incorrect range CSV columns")
        rows = list(reader)
    if len(rows) != 6:
        raise RuntimeError(f"expected 6 counter rows, got {len(rows)}")
    values = {}
    dispatch_ids = set()
    for row in rows:
        ordinal, replay_pass = int(row["Range_Dispatch"]), int(row["Replay_Pass"])
        counter = "GRBM_COUNT" if replay_pass == 1 else "SQ_WAVES"
        key = ordinal, replay_pass
        if row["Range_Id"] != "42" or ordinal not in (1, 2) or replay_pass not in (0, 1, 2):
            raise RuntimeError(f"incorrect range identity: {row}")
        if row["Counter_Name"] != counter or key in values:
            raise RuntimeError(f"incorrect pass attribution: {row}")
        value = float(row["Counter_Value"])
        if not math.isfinite(value):
            raise RuntimeError("nonfinite counter value")
        values[key] = value
        dispatch_ids.add(int(row["Dispatch_Id"]))
    if len(dispatch_ids) != 6:
        raise RuntimeError("each host re-executed dispatch needs its own global id")
    for ordinal in (1, 2):
        if values[ordinal, 0] <= 0 or values[ordinal, 0] != values[ordinal, 2]:
            raise RuntimeError("repeated SQ_WAVES must agree for each range dispatch")
    print("range-replay: CSV verified rows=6")
    return 0


if __name__ == "__main__":
    sys.exit(main())
