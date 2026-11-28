'''
t: term
d: document (list containing terms [t_1, t_2, t_3, ..., t_n])
D: corpus (list containing documents lists [d_1, d_2, d_3, ..., d_n])
'''
import pandas as f

data=f.read_csv("WELFake_Dataset.csv")

print(data.shape)

print(data.columns)

print(data.head())


data.info

import math

def TF(t, d):

    if len(d) == 0:
        return 0

    return d.count(t) / len(d)

def IDF(t, D):

    doc_con_t = 0

    for d in D:
        if t in d:
            doc_con_t += 1

    return math.log(len(D) / (doc_con_t + 1), 10)

def Vectorize(d, D, vocab):

    scores = []

    for t in vocab:
        scores.append(TF(t, d) * IDF(t, D))

    return scores

def Sigmoid(z):

    if z >= 0:
        return 1 / (1 + math.exp(-z))

    e = math.exp(z)
    return e / (1 + e)

'''
This function implements training the model
X: Vectors (X = [Score[i],) for label per document
Y = [0 or 1, 0 or 1, ...] if D = [true or false, true or false, ...]
lr: learning rate
epochs: full passes to make over the training data
'''

def Train(X, Y, lr, epochs):

    w = [0.0] * len(X[0])
    b = 0.0

    for _ in range(epochs):
        for x, label in zip(X, Y):

            z = b
            for i in range(len(x)):
                z += w[i] * x[i]

            p = Sigmoid(z)
            err = p - label

            for i in range(len(w)):
                w[i] -= lr * err * x[i]
            b -= lr * err

    return w, b

def Predict(d, D, vocab, w, b):

    x = Vectorize(d, D, vocab)

    z = b
    for i in range(len(x)):
        z += w[i] * x[i]

    return Sigmoid(z)

D = [
    ["good", "movie", "great", "acting"],
    ["bad", "movie", "terrible", "plot"],
    ["great", "plot", "good", "story"],
    ["terrible", "bad", "boring", "story"],
]
Y = [1, 0, 1, 0]

vocab = ["good", "bad", "great", "terrible"]

X = [Vectorize(d, D, vocab) for d in D]
w, b = Train(X, Y, 1, 2000)

print(Predict(["great", "good", "story"], D, vocab, w, b))
print(Predict(["terrible", "boring"], D, vocab, w, b))
