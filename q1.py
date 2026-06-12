import pandas as pd

# data 
data = {
    'Attendance' : [30,40,50,60,70,80,90,100],
    'Marks' : [15,20,25,30,40,60,80,100],
    "Assignments" :[0,1,2,3,4,4,5,5],
    "Study_hours" :[0,1,2,3,4,5,6,7],
    'Result' : ['fail','fail','fail','fail','Pass','Pass','Pass','Pass']
}
name = input("Enter your name : ")

# dataframe
df = pd.DataFrame(data)
print("\n info"+80*"-")
print(df.info())
print(df.isnull().sum())
print(df)
print("\n"+80*"-")

# feature and label
x = df[['Attendance','Marks','Assignments','Study_hours']] 
y = df['Result'] 

from sklearn.model_selection import train_test_split                    # shuffle 
X_train, X_test, y_train, y_test = train_test_split(x, y,test_size=0.2, random_state=42)
# model import                                                         
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier()

# train model on data
model.fit(X_train, y_train)
try:
    attendence = int(input(f"{name} your attendence is : "))
    marks = int(input(f"{name} your previous marks is : "))
    assignments = int(input(f"{name} How many number of assignments have you submitted ? :"))
    study_hours = int(input(f"{name} your study hours in a day ? :"))
except ValueError:
    print (f"{name} input must be integer form")
    exit()

result = [[attendence,marks,assignments,study_hours]]
prediction = model.predict(result)


from sklearn.metrics import accuracy_score

test_prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, test_prediction)

print("Accuracy:", accuracy)



print("\n" + "-"*80)

if prediction[0] == "Pass":
    print(f"🎉 Congratulations {name}!")
    print("Predicted Result: PASS")
else:
    print(f"📚 {name}, keep working hard!")
    print("Predicted Result: FAIL")
    print("Focus on attendance, assignments and study hours.")

print("-"*80)


from sklearn import tree
import matplotlib.pyplot as plt
plt.figure(figsize=(20,6))
tree.plot_tree(model, filled=True)
plt.show()

