import kagglehub
import shutil
from pathlib import Path

print("Downloading PaySim dataset...")

path = kagglehub.dataset_download("ealaxi/paysim1")

dataset_path = Path(path)
csv_files = list(dataset_path.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("CSV file not found!")

output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

shutil.copy2(csv_files[0], output_dir / "paysim.csv")

print("Dataset downloaded successfully!")
print("Saved at: data/raw/paysim.csv")