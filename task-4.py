from sklearn.neighbors import KNeighborsClassifier

X = [[1], [2], [3], [6], [7], [8]]
y = ['Swipe', 'Swipe', 'Swipe', 'Tap', 'Tap', 'Tap']

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

prediction = model.predict([[5]])

print("Predicted Gesture:", prediction[0])
