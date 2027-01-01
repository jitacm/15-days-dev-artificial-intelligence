
"""Run FlowerSense model training and evaluation."""

from src.load_data import load_data, select_data
from src.train import (
    make_model,
    split_data,
    evaluate,
    get_confusion_matrix,
    get_classification_report,
    save_model,
    load_model,
)


def main():
    print("FlowerSense | Flower species classification")

    # Load dataset
    frame = load_data()
    print("Dataset shape:", frame.shape)
    print(frame.head().to_string(index=False))

    # Separate features and target
    features, target = select_data(frame)

    # Split dataset
    X_train, X_test, y_train, y_test = split_data(features, target)

    # Train model
    model = make_model()
    model.fit(X_train, y_train)

    # Save and reload trained model
    save_model(model)
    model = load_model()
    print("Saved model loaded successfully!")

    # Evaluate model
    score = evaluate(model, X_test, y_test)
    print(f"\nAccuracy: {score:.2%}")

    print("\nConfusion Matrix:")
    print(get_confusion_matrix(model, X_test, y_test))

    print("\nClassification Report:")
    print(get_classification_report(model, X_test, y_test))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as error:
        raise SystemExit(f"Cannot continue: {error or 'input cancelled'}")
