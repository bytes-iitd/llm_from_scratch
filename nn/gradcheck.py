"""Check handwritten derivatives by nudging one number at a time."""

import numpy as np


def numerical_gradient(loss_function, parameter, index, epsilon=1e-5):
    """Estimate the slope from the loss just above and below one value."""
    original = parameter[index]
    try:
        parameter[index] = original + epsilon
        higher = loss_function()
        parameter[index] = original - epsilon
        lower = loss_function()
    finally:
        parameter[index] = original
    return (higher - lower) / (2 * epsilon)


def check_gradients(model, windows, targets, checks_per_array=8):
    """Sample each parameter array, including rows of letters we actually saw."""
    from nn.functional import cross_entropy, softmax

    def loss():
        return cross_entropy(softmax(model.forward(windows)), targets)

    _, gradients = model.loss_and_gradients(windows, targets)
    rng = np.random.default_rng(42)
    errors = {}
    for name, parameter in model.parameters().items():
        largest_error = 0.0
        for _ in range(checks_per_array):
            if name == "embeddings":
                index = (rng.choice(np.ravel(windows)), rng.integers(parameter.shape[1]))
            else:
                index = tuple(rng.integers(size) for size in parameter.shape)
            estimated = numerical_gradient(loss, parameter, index)
            actual = gradients[name][index]
            if not np.isclose(actual, estimated, atol=1e-7, rtol=1e-4):
                raise AssertionError(f"{name}{index}: backward {actual}, numerical {estimated}")
            largest_error = max(largest_error, abs(actual - estimated))
        errors[name] = largest_error
    return errors


if __name__ == "__main__":
    from models.nano_15 import AryaNano15
    from tokenizer import encode

    windows = [encode("hello he"), encode("hello he"), encode("Once upo")]
    errors = check_gradients(AryaNano15(), windows, encode("lln"))
    for name, error in errors.items():
        print(f"PASS {name}: largest sampled error {error:.2e}")
