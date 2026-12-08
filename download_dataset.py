
import kagglehub
import shutil
from pathlib import Path

print("Downloading PaySim dataset...")

path = kagglehub.dataset_download("ealaxi/paysim1")

dataset_path = Path(path)
csv_files = list(dataset_path.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV file found!")

output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

source_file = csv_files[0]
destination = output_dir / "paysim.csv"

shutil.copy2(source_file, destination)

print("Dataset downloaded successfully!")
print("Saved at:", destination)
