import matplotlib.pyplot as plt
import numpy as np
from sklearn import svm
from sklearn import datasets

X = np.array([0.2, 0.9, 1.7, 2.6, 3.4, 4.3, 5.1, 6.0,
6.8, 7.7, 8.5, 9.3, 10.1, 10.9, 11.8, 12.6])
y = np.array([7.8, 6.5, 8.2, 7.1, 9.0, 8.4, 2.8, 1.5,
3.2, 2.0, 4.1, 3.0, 5.0, 3.8, 4.7, 2.5])

plt.figure(figsize=(7, 5))
plt.scatter(X, y, s=70)
plt.grid(True, alpha=0.3)
plt.show()

training_X = np.vstack((X, y)).T
training_y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

clf = svm.SVC(kernel='linear', C=1.0)

clf.fit(training_X, training_y)
w = clf.coef_[0]
a = -w[0] / w[1]
x_line = np.linspace(0, 14, 300)
y_line = -(w[0] * x_line + clf.intercept_[0]) / w[1]
plt.figure(figsize=(7, 5))
plt.plot(x_line, y_line, 'k-')
plt.scatter(training_X[:, 0], training_X[:, 1],
c=training_y, s=70)
plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
s=110, facecolors='none', edgecolors='black',
linewidths=1.3)
plt.grid(True, alpha=0.3)
plt.show()

circle_X, circle_y = datasets.make_circles(
n_samples=460, noise=0.07, factor=0.58, random_state=333
)

model = svm.SVC(kernel='rbf', C=1.0).fit(circle_X, circle_y)

x = np.linspace(circle_X[:, 0].min() - 0.2,
circle_X[:, 0].max() + 0.2, 100)
y = np.linspace(circle_X[:, 1].min() - 0.2,
circle_X[:, 1].max() + 0.2, 100)
xx, yy = np.meshgrid(x, y)
Z = model.decision_function(
np.c_[xx.ravel(), yy.ravel()]
).reshape(xx.shape)

plt.figure(figsize=(7, 5))
plt.scatter(circle_X[:, 0], circle_X[:, 1], c=circle_y, s=45)
plt.contour(xx, yy, Z, levels=[0], colors='purple', alpha=0.7)
plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
s=65, facecolors='none', edgecolors='black', linewidths=1.0)
plt.grid(True, alpha=0.3)
plt.show()
