import numpy as np

def bias_variance_decomp(predictions, y_true):
    """
    Compute the empirical bias-variance decomposition from bootstrap predictions.

    Args:
        predictions: array-like of shape (B, M) - predictions from B models at M test points
        y_true: array-like of shape (M,) - true target values

    Returns:
        dict with keys 'bias_squared', 'variance', 'mse'
    """
    y_hat = np.asarray(predictions)
    y = np.asarray(y_true)
    f_hat = np.mean(y_hat,axis=0)
    bias_2 = np.mean((f_hat-y)**2)
    variance = np.mean((y_hat-f_hat)**2)
    mse = np.mean((y_hat-y)**2)

    return {'bias_squared':bias_2,'variance':variance, 'mse':mse}