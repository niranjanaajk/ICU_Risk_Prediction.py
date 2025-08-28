import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Mock dataset
data = pd.DataFrame({
    'age': [45, 67, 34, 80],
    'blood_pressure': [120, 150, 110, 160],
    'heart_rate': [85, 95, 75, 105],
    'icu_mortality': [0, 1, 0, 1]
})

X = data[['age', 'blood_pressure', 'heart_rate']]
y = data['icu_mortality']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Sample prediction:", model.predict(X_test))   
