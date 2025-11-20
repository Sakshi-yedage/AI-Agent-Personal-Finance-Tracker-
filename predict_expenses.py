import joblib
import pandas as pd

clf = joblib.load("models/expense_clf.joblib")

def predict_category(description):
    new_data = pd.DataFrame([{'description': description}])
    return clf.predict(new_data)[0]

if __name__ == "__main__":
    print(predict_category("riksha"))
