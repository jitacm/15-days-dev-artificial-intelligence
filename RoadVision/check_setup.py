"""Check the files RoadVision needs and list the sign classes."""

from src.data_loader import FILE, MODEL, LABELS


def status(path):
    return "found" if path.is_file() else "missing"


if __name__ == "__main__":
    print(f"Dataset ({FILE.name}): {status(FILE)}")
    print(f"Model ({MODEL.name}): {status(MODEL)}")
    if not FILE.is_file():
        print("To create the dataset, run: python prepare_data.py")
    if not MODEL.is_file():
        print("To create the model, run: python train.py")

    print(f"\nSupported sign classes: {len(LABELS)}")
    for class_id, name in LABELS.items():
        print(f"{class_id:>3}  {name}")