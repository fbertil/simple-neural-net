import random
import math
import numpy as np
import matplotlib.pyplot as plt


def make_data(n=20, seed=0):
    random.seed(seed)
    X = []
    y = []
    for _ in range(n):
        x1 = random.uniform(-1, 1)
        x2 = random.uniform(-1, 1)

        label = 1 if (x1 + x2) > 0 else 0
        X.append([x1, x2])
        y.append(label)
    return X, y


X, y = make_data()

def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def predict_one(x, w, b):
    z = w[0] * x[0] + w[1] * x[1] + b
    return sigmoid(z)

w = [0.0, 0.0]
b = 0.0

def train(X, y, lr = 0.1, epochs=200):
    w = [0.0, 0.0]
    b = 0.0

    for epoch in range(epochs):
        total_loss = 0.0

        for i in range(len(X)):
            x1, x2 = X[i]
            yi = y[i]

            # predictions
            p = predict_one([x1,x2], w, b)

            # calculate error
            error = p - yi

            # update the weight and bias
            w[0] -= lr * error * x1
            w[1] -= lr * error * x2
            b -= lr * error

            # loss
            total_loss += error ** 2
        # avg out loss over the dataset
        avg_loss = total_loss / len(X)

        if epoch % 20 == 0:
            print(f"epoch {epoch:3d} | loss {avg_loss:.4f} | w={w} b={b:.4f}")
        
    return w, b


def predict_label(x, w, b):
    p = predict_one(x, w, b)
    return 1 if p >= 0.5 else 0


def main():
    X, y = make_data()

    w = [0.0, 0.0]
    b = 0.0

    print("\nPredictions for first 5 points:")
    for i in range(5):
        p = predict_one(X[i], w, b)
        print("x =", X[i], "pred =", round(p,3), "true =", y[i])

    correct = 0
    for i in range(len(X)):
        if predict_label(X[i], w, b) == y[i]:
            correct += 1

    print("\nAccuracy with zero weights:", correct / len(X))

    w, b = train(X, y, lr=0.1, epochs=200)

    print("\nAfter train:")
    correct = 0
    for i in range(len(X)):
        p = predict_one(X[i], w, b)
        pred = 1 if p >= 0.5 else 0
        if pred == y[i]:
            correct += 1

    print("final accuracy:", correct / len(X))
    print("final w:", w, "final b:", b)

    xs = np.linspace(-1.1, 1.1, 200)
    ys = np.linspace(-1.1, 1.1, 200)
    xx, yy = np.meshgrid(xs, ys)

    probs = 1 / (1 + np.exp(-(w[0]*xx + w[1]*yy + b)))

    plt.contourf(xx, yy, probs, levels=20, alpha=0.3)
    plt.colorbar(label="P(class=1)")

    x1_class0 = [X[i][0] for i in range(len(X)) if y[i] == 0]
    x2_class0 = [X[i][1] for i in range(len(X)) if y[i] == 0]

    x1_class1 = [X[i][0] for i in range(len(X)) if y[i] == 1]
    x2_class1 = [X[i][1] for i in range(len(X)) if y[i] == 1]

    plt.scatter(x1_class0, x2_class0)
    plt.scatter(x1_class1, x2_class1)

    x_vals = [-1,1]
    y_vals = [-(w[0]*x + b)/w[1] for x in x_vals]

    plt.plot(x_vals, y_vals)

    plt.show()

if __name__ == "__main__":
    main()