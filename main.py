import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load the dataset 
data = pd.read_csv("student_data.csv")

# Input Features 
X = data[["study_hours", "attendance", "previous_score"]]

# Target/ Result
y = data["result"]

# Training aur testing data 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Machine Learning model
model=DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Test data are prediction
predictions = model.predict(X_test)

accuracy = model.score(X_test, y_test)

print("Actual Results:",list(y_test))
print("Predicted Results:",list(predictions))
print("Accuracy of the model:", accuracy)

print("\n--- Student Performance Prediction ---")

study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous_score = float(input("Enter previous score: "))

new_student = pd.DataFrame({
    "study_hours": [study_hours],
    "attendance": [attendance],
    "previous_score": [previous_score]  
})

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Prediction: Good performance.")
else:
    print("Prediction: Poor performance.")
    
