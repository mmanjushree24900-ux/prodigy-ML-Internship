from sklearn import svm

X = [[0, 0], [1, 1]]
y = [0, 1]

model = svm.SVC()
model.fit(X, y)

prediction = model.predict([[2, 2]])

print("Predicted Class:", prediction[0])
