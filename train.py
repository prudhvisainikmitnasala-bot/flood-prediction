import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load the dataset
print("Loading data...")
df = pd.read_csv('data.csv')

# 2. Separate features (X) and target/label (y)
X = df[['Rainfall_mm', 'River_Level_m', 'Humidity_Pct']]
y = df['Flood_Occurred']

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Initialize and train the ML Model
print("Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# 5. Make predictions and evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Training Complete!")
print(f"Accuracy: {accuracy * 100:.2f}%")

# 6. Test it with custom input data
sample_input = [[180, 5.5, 88]] # High rainfall, high river level, high humidity
prediction = model.predict(sample_input)
result = "Flood Expected" if prediction[0] == 1 else "No Flood Expected"
print(f"Prediction for custom input {sample_input}: {result}")