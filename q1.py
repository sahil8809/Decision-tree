from sklearn.neighbors import KNeighborsClassifier
# Feature = [action_rating, romance_rating]
X = [[5, 1], [1, 5], [4, 2], [2, 4], [3, 5]]
y = ["Action", "Romance", "Action", "Romance", "Romance"]
# New user's preference
new_user = [[2,5]]
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)
prediction = model.predict(new_user)
print("Recommended Genre:", prediction[0])

# predict on majority value if k is gteater than 1 