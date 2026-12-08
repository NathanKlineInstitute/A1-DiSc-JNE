from pathlib import Path
import re
import sys

DATA_ROOT = Path("/home/aland/data")
CONDITIONS = ["peak", "mid", "low", "off_best"]

def trial_number(path):
    match = re.search(r"_trial_(\d+)", path.name)
    return int(match.group(1)) if match else 999999

all_valid = True

for condition in CONDITIONS:
    trials = sorted(
        DATA_ROOT.glob(f"{condition}_trial_*"),
        key=trial_number
    )
    baseline = DATA_ROOT / f"{condition}_baseline"

    print(f"\n{condition.upper()}")
    print(f"Trials found: {len(trials)}")
    print(f"Baseline found: {baseline.exists()}")
    print(f"Baseline path: {baseline}")

    for trial in trials:
        print(f"  {trial.name}")

    if len(trials) != 25 or not baseline.exists():
        all_valid = False

print("\n" + "=" * 60)

if all_valid:
    print("DATA CHECK PASSED")
else:
    print("DATA CHECK FAILED")
    sys.exit(1)
