# src/models/training_base.py
from abc import ABC, abstractmethod

class TrainableModel(ABC):
    @abstractmethod
    def train_model(self, data, *args, **kwargs):
        ...

    @abstractmethod
    def predict_dataset(self, inputs, *args, **kwargs):
        ...
