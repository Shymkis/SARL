import numpy as np
from sklearn.linear_model import LinearRegression

class LinearRegressionSurrogate:
    def __init__(self):
        self.models = []

    def fit(self, X, Y):
        X_mat = np.array([[v for v in x.values()] for x in X])
        Y_mat = np.array(Y)
        self.models = []
        for i in range(Y_mat.shape[1]):
            model = LinearRegression()
            model.fit(X_mat, Y_mat[:, i])
            self.models.append(model)

    def predict(self, x):
        x_vec = np.array([v for v in x.values()]).reshape(1, -1)
        return [model.predict(x_vec)[0] for model in self.models]
