import numpy as np
from sklearn.linear_model import LinearRegression

class ScorePredictor:

    def __init__(self):
        self.model = LinearRegression()

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, data):
        data = np.array(data)
        return self.model.predict(data)