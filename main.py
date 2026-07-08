import pandas as pd


from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score



model = DecisionTreeClassifier(random_state=42)


df = pd.read_csv('student_jobs.csv')

# print(df.isna().sum())

# print(df.dtypes)

avg_gpa = df['gpa'].mean()

avg_py = df['python_skill'].mean()

commonJob = df['preferred_job'].mode()[0]
# print(commonJob)

# print(avg_py)

# print(f"{avg_gpa:.2f}")

X = df.drop('preferred_job',axis = 1)
y = df['preferred_job']

# print(X.head())

X['has_car'] = X['has_car'].map({
    'Yes':1,
    'No':0
})
# print(y.head())
# print(X.head())
# print(X.dtypes)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model.fit(X_train,y_train)
predictions = model.predict(X_test)

# print(predictions)
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy *100:.2f}")


print("Prection | Actual")

for pred, actual in zip(predictions,y_test):
    print(f"{pred:10} | {actual}")



new_student = [[
    3.9,  # GPA
    10,    # customer_service
    10,    # python_skill
    10,    # communication
    40,   # availability_hours
    1,    # previous_jobs
    1     # has_car
]]
pred = model.predict(new_student)

print(pred)

import pickle

with open("job_predictor.pkl", "wb") as f:
    pickle.dump(model, f)