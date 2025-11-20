import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

# Load dataset
df = pd.read_csv("expenses.csv")  # contains: description, category

# Features and labels
X = df[['description']]
y = df['category']

# Balance category weights
classes = y.unique()
class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
class_weights_dict = {classes[i]: class_weights[i] for i in range(len(classes))}

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('desc', OneHotEncoder(handle_unknown='ignore'), ['description'])
    ],
    remainder='drop'
)

# Model
model = RandomForestClassifier(
    n_estimators=300,
    class_weight=class_weights_dict,
    random_state=42
)

# Pipeline
clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

# Train
clf.fit(X, y)

# Evaluate
y_pred = clf.predict(X)
print(classification_report(y, y_pred))

# Save model
joblib.dump(clf, "models/expense_clf.joblib")

print("Model trained & saved successfully!")
