# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("student-por.csv")

print("First 5 rows:")
print(df.head())

# Create target column from G3
df['Final_Result'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

# Drop G1, G2, G3 (optional but cleaner)
df = df.drop(['G1', 'G2', 'G3'], axis=1)

# Convert categorical → numerical
df = pd.get_dummies(df, drop_first=True)

# Split data
from sklearn.model_selection import train_test_split

X = df.drop("Final_Result", axis=1)
y = df["Final_Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

model1 = LogisticRegression(max_iter=1000)
model2 = DecisionTreeClassifier()

model1.fit(X_train, y_train)
model2.fit(X_train, y_train)

# Predictions
y_pred1 = model1.predict(X_test)
y_pred2 = model2.predict(X_test)

# Adding predictions to test data
results = X_test.copy()
results['Actual'] = y_test
results['Predicted'] = y_pred1

# Identify weak students (Predicted = 0 → Fail)
weak_students = results[results['Predicted'] == 0]

print("\n--- Weak Students (At Risk) ---")
print(weak_students)

print("\nTotal Weak Students:", len(weak_students))

# Evaluation
from sklearn.metrics import accuracy_score, confusion_matrix

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred1))
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred2))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred1)

plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j], ha='center', va='center', color='black')

plt.show()