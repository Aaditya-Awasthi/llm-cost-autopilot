import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class SetFitClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        base_model="sentence-transformers/all-MiniLM-L6-v2",
        epochs=1,
        num_iterations=5,
        batch_size=16,
        seed=42,
    ):
        self.base_model = base_model
        self.epochs = epochs
        self.num_iterations = num_iterations
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, x, y):
        from datasets import Dataset
        from setfit import SetFitModel, Trainer, TrainingArguments

        self.model_ = SetFitModel.from_pretrained(self.base_model)
        data = Dataset.from_dict({"text": list(x), "label": [int(v) for v in y]})
        args = TrainingArguments(
            batch_size=self.batch_size,
            num_epochs=self.epochs,
            num_iterations=self.num_iterations,
            seed=self.seed,
            show_progress_bar=False,
        )
        Trainer(model=self.model_, args=args, train_dataset=data).train()
        self.classes_ = np.array(sorted({int(v) for v in y}))
        return self

    def predict(self, x):
        return np.asarray(self.model_.predict(list(x))).astype(int)