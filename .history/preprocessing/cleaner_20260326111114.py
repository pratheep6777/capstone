import pandas as pd

class DataCleaner:

    def __init__(self, path):
        self.path = path

    def load(self):
        data = pd.read_csv(self.path)
        return data

    def clean(self, data):
        data = data.dropna()
        return data