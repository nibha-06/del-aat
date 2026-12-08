    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set(xlabel="Predicted Digit", ylabel="Actual Digit",
           title="Spoken Digit Classification - Confusion Matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(confusion[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nPlots saved in: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Train a Vanilla RNN spoken-digit classifier.")
    parser.add_argument("--data", default="mfcc_digits.npz", help="Path to prepared MFCC .npz dataset.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--hidden-size", type=int, default=64, help="Number of RNN hidden units.")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Learning rate.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated plots.")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.hidden_size < 1:
        parser.error("epochs, batch-size, and hidden-size must be positive.")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive.")

    np.random.seed(42)
    X_train, y_train, X_test, y_test, classes = load_dataset(args.data)

    print("\nDATASET")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("MFCC features:", X_train.shape[2])
    print("Time steps:", X_train.shape[1])
    print("Classes:", classes)

    numerical_gradient_check()

    model = VanillaRNN(X_train.shape[2], args.hidden_size, len(classes))
    train_losses, test_accuracies = [], []
    print("\nTRAINING RNN MODEL")

    for epoch in range(args.epochs):
        indices = np.random.permutation(len(X_train))
        epoch_loss, batches = 0.0, 0

        for start in range(0, len(X_train), args.batch_size):
            batch_indices = indices[start:start + args.batch_size]
            xb, yb = X_train[batch_indices], y_train[batch_indices]
            probabilities, cache = model.forward(xb)
            loss = model.loss(probabilities, yb)
            gradients = model.backward(probabilities, yb, cache)
            model.update(gradients, args.learning_rate)
            epoch_loss += loss
            batches += 1

        epoch_loss /= batches
        accuracy = model.accuracy(X_test, y_test)
        train_losses.append(epoch_loss)
        test_accuracies.append(accuracy)
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy * 100:.2f}%"
        )

    predictions = model.predict(X_test)
    accuracy = np.mean(predictions == y_test)
    print("\nFINAL MODEL RESULTS")
    print("----------------------------")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("Total Test Samples:", len(y_test))
    print("\nSample Predictions:")
    for i in range(min(10, len(y_test))):
        print(f"Actual Digit: {classes[y_test[i]]} | Predicted Digit: {classes[predictions[i]]}")

    save_visualizations(
        model, X_test, y_test, predictions, classes,
        train_losses, test_accuracies, Path(args.output_dir)
    )
    print("\nRNN IMPLEMENTATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
