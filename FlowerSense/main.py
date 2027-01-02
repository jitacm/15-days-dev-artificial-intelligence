"""FlowerSense command line: predict using the saved model, or train on demand."""
import argparse
from src.predict import load_model, predict_details
from src.train import run_training

PROMPTS = ["Sepal length (cm)", "Sepal width (cm)", "Petal length (cm)", "Petal width (cm)"]


def main():
    parser = argparse.ArgumentParser(description="FlowerSense | Iris species classification")
    parser.add_argument("--train", action="store_true", help="Retrain, evaluate and save model")
    parser.add_argument("--predict", type=float, nargs=4, metavar=("SL", "SW", "PL", "PW"), help="Four measurements in cm")
    args = parser.parse_args()
    if args.train:
        results = run_training()
        m = results["metrics"]
        print(f"Selected model: {m['selected_model']} | Train/test: {m['train_rows']}/{m['test_rows']} | Test accuracy: {m['test_accuracy']:.2%}")
        if args.predict is None:
            return
    model = load_model()
    values = args.predict if args.predict is not None else [float(input(p + ": ")) for p in PROMPTS]
    result = predict_details(model, values)
    print("Predicted species:", result["species"])
    print("Estimated class probabilities (not calibrated guarantees):")
    for label, probability in result["probabilities"].items():
        print(f"  {label}: {probability:.2%}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
