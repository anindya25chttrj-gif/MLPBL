import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle

# 1. Load the dataset
df = pd.read_csv('heart (2).csv')

# 2. Separate features (X) and the target (y)
X = df.drop('target', axis=1)
y = df['target']

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scale the features (Important for Regression models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 5. Train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# 6. Save the model and the scaler to a file
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)

print("Model successfully trained and saved as model.pkl")