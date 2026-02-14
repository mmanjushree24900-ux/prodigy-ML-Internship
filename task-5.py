from sklearn.neighbors import KNeighborsClassifier

# Calories, Protein, Carbs, Fat
X = [
    [266, 11, 33, 10],
    [295, 17, 30, 12],
    [150, 5, 20, 5],
    [200, 8, 28, 3],
    [350, 4, 45, 15]
]

y = ["Pizza", "Burger", "Salad", "Sushi", "Cake"]

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

sample = [[280, 12, 35, 11]]

prediction = model.predict(sample)

print("Predicted Food:", prediction[0])
print("Estimated Calories:", sample[0][0], "kcal")
