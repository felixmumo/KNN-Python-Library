#k nearest neighbor code
import numpy as np
import openpyxl
#create excel file
wb = openpyxl.Workbook()
sheet = wb.active
#write data to excel file
data = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12],
    [13, 14, 15]
]
for row in data:
    sheet.append(row)
wb.save("data.xlsx")
#k nearest neighbor class
class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)

    def _predict(self, x):
        # Compute distances between x and all examples in the training set
        distances = np.linalg.norm(self.X_train - x, axis=1)
        # Sort by distance and return indices of the first k neighbors
        k_indices = np.argsort(distances)[:self.k]
        # Extract the labels of the k nearest neighbor
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        # Return the most common class label among the neighbors
        most_common = max(set(k_nearest_labels), key=k_nearest_labels.count)
        return most_common
# Example usage
if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    # Load the iris dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split the dataset into a training set and a test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create an instance of KNN and fit the model
    knn = KNN(k=3)
    knn.fit(X_train, y_train)

    # Predict the labels for the test set
    predictions = knn.predict(X_test)

    print("Predicted labels:", predictions)
    print("True labels:", y_test)
    