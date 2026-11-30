import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    n,d = np.shape(X)
    weights = np.zeros((1,d))
    bias = 0.0

    for i in range(max_iter):
        e = weights@X.T+bias-y
        dw = (1/n)*e@X+alpha1*np.sign(weights)+2*alpha2*weights
        db = np.mean(e)
        new_weights = weights-learning_rate*dw
        bias = bias-learning_rate*db
        weight_change = new_weights-weights
        weights = new_weights
        if np.sum(np.abs(dw))<tol:
            break

    return weights.flatten(),bias