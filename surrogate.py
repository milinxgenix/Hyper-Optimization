from sklearn.gaussian_process import GaussianProcessRegressor

class SurrogateModel:

    def __init__(self):
        self.model = GaussianProcessRegressor()
        self.X = []
        self.y = []

    def update(self, params, score):
        self.X.append(params)
        self.y.append(score)

    def train(self):
        if len(self.X) > 3:
            self.model.fit(self.X, self.y)

    def predict(self, params):
        return self.model.predict([params])[0]
