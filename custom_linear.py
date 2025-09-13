# custom_models.py
import numpy as np
import matplotlib.pyplot as plt

def r2(y_true, y_pred):
    """Compute R^2 score"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

class LinearRegression:
    def __init__(self, lr=0.001, num_iter=50000, reg_type='none', lambda_=0.1,
                 init_type='xavier', use_momentum=False, momentum=0.9,
                 gd_type='mini', batch_size=32, verbose=False):
        """
        lr: learning rate
        num_iter: number of iterations (epochs)
        reg_type: 'none', 'l1', 'l2'
        lambda_: regularization strength
        init_type: 'zeros' or 'xavier'
        use_momentum: True/False
        momentum: momentum factor (0-1)
        gd_type: 'batch', 'mini', 'stochastic'
        batch_size: used if gd_type='mini'
        verbose: print progress every 5000 iterations
        """
        self.lr = lr
        self.num_iter = num_iter
        self.reg_type = reg_type
        self.lambda_ = lambda_
        self.init_type = init_type
        self.use_momentum = use_momentum
        self.momentum = momentum
        self.gd_type = gd_type
        self.batch_size = batch_size
        self.verbose = verbose
        self.weights = None
        self.velocity = None

    def _init_weights(self, n_features):
        if self.init_type == 'zeros':
            return np.zeros((n_features + 1,))
        elif self.init_type == 'xavier':
            limit = np.sqrt(1.0 / max(1, n_features))
            return np.random.uniform(-limit, limit, (n_features + 1,))
        else:
            raise ValueError("init_type must be 'zeros' or 'xavier'")

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        X_bias = np.insert(X, 0, 1.0, axis=1)
        n_features = X.shape[1]
        self.weights = self._init_weights(n_features)
        self.velocity = np.zeros_like(self.weights) if self.use_momentum else None
        n_samples = X_bias.shape[0]

        for iteration in range(1, self.num_iter + 1):
            if self.gd_type == 'batch':
                indices = np.arange(n_samples)
            elif self.gd_type == 'stochastic':
                indices = np.random.randint(0, n_samples, 1)
            elif self.gd_type == 'mini':
                if self.batch_size >= n_samples:
                    indices = np.arange(n_samples)
                else:
                    indices = np.random.choice(n_samples, self.batch_size, replace=False)
            else:
                raise ValueError("gd_type must be one of 'batch', 'mini', 'stochastic'")

            X_batch = X_bias[indices]
            y_batch = y[indices]
            y_pred = X_batch.dot(self.weights)
            error = y_pred - y_batch
            grad = (X_batch.T.dot(error)) / len(X_batch)

            if self.reg_type == 'l1':
                grad[1:] += (self.lambda_ * np.sign(self.weights[1:])) / len(X_batch)
            elif self.reg_type == 'l2':
                grad[1:] += (self.lambda_ * self.weights[1:]) / len(X_batch)

            if self.use_momentum:
                self.velocity = self.momentum * self.velocity - self.lr * grad
                self.weights += self.velocity
            else:
                self.weights -= self.lr * grad

            if self.verbose and iteration % 5000 == 0:
                mse_batch = np.mean(error ** 2)
                print(f"Iteration {iteration}/{self.num_iter}, MSE: {mse_batch:.6f}")

    def predict(self, X):
        X = np.asarray(X)
        X_bias = np.insert(X, 0, 1.0, axis=1)
        return X_bias.dot(self.weights)

    def r2(self, X, y):
        y_pred = self.predict(X)
        return r2(y, y_pred)

    def plot_feature_importance(self, feature_names):
        coeffs = self.weights[1:]
        feature_names = list(feature_names)
        if len(coeffs) != len(feature_names):
            min_len = min(len(coeffs), len(feature_names))
            coeffs = coeffs[:min_len]
            feature_names = feature_names[:min_len]

        plt.figure(figsize=(10, 6))
        plt.bar(feature_names, np.abs(coeffs))
        plt.xlabel('Features')
        plt.ylabel('Absolute Coefficient Value')
        plt.title('Feature Importance (by coefficient magnitude)')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()
