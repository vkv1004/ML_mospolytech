import numpy as np

#Из теории
class Tensor(object):
    _id_counter = 0

    def __init__(self, data, creators=None, operation_on_creation=None, autograd=False, id=None):
        self.data = np.array(data, dtype=np.float64)
        self.creators = creators
        self.operation_on_creation = operation_on_creation
        self.grad = None
        self.autograd = autograd

        if id is None:
            self.id = Tensor._id_counter
            Tensor._id_counter += 1
        else:
            self.id = id

        self.children = {}
        if creators is not None:
            for creator in creators:
                if self.id not in creator.children:
                    creator.children[self.id] = 1
                else:
                    creator.children[self.id] += 1

    def check_grads_from_children(self):
        for child_id in self.children:
            if self.children[child_id] != 0:
                return False
        return True

    def backward(self, grad=None, grad_origin=None):
        if self.autograd:
            if grad is None:
                grad = Tensor(np.ones_like(self.data))

            if grad_origin is not None:
                if grad_origin.id in self.children and self.children[grad_origin.id] > 0:
                    self.children[grad_origin.id] -= 1

            if self.grad is None:
                self.grad = grad
            else:
                self.grad = Tensor(self.grad.data + grad.data)

            if self.creators is not None and (self.check_grads_from_children() or grad_origin is None):
                if self.operation_on_creation == "+":
                    self.creators[0].backward(self.grad, self)
                    self.creators[1].backward(self.grad, self)
                elif self.operation_on_creation == "-1":
                    self.creators[0].backward(self.grad.__neg__(), self)
                elif self.operation_on_creation == "-":
                    self.creators[0].backward(self.grad, self)
                    self.creators[1].backward(self.grad.__neg__(), self)
                elif self.operation_on_creation == "*":
                    self.creators[0].backward(self.grad * self.creators[1], self)
                    self.creators[1].backward(self.grad * self.creators[0], self)
                elif self.operation_on_creation == "dot":
                    temp_0 = self.grad.dot(self.creators[1].transpose())
                    self.creators[0].backward(temp_0, self)
                    temp_1 = self.grad.transpose().dot(self.creators[0]).transpose()
                    self.creators[1].backward(temp_1, self)
                elif self.operation_on_creation == "transpose":
                    self.creators[0].backward(self.grad.transpose(), self)
                elif self.operation_on_creation == "sigmoid":
                    ones = Tensor(np.ones_like(self.grad.data))
                    self.creators[0].backward(self.grad * (self * (ones - self)), self)
                elif self.operation_on_creation == "tanh":
                    ones = Tensor(np.ones_like(self.grad.data))
                    self.creators[0].backward(self.grad * (ones - (self * self)), self)
                elif self.operation_on_creation == "relu":
                    relu_grad = Tensor((self.creators[0].data > 0).astype(np.float64))
                    self.creators[0].backward(self.grad * relu_grad, self)
                elif self.operation_on_creation == "softmax":
                    self.creators[0].backward(Tensor(self.grad.data), self)
                # === НОВАЯ ОПЕРАЦИЯ: sqrt ===
                elif self.operation_on_creation == "sqrt":
                    # Производная sqrt(x) = 1 / (2 * sqrt(x))
                    # Добавляем 1e-8 для защиты от деления на ноль
                    deriv = Tensor(1.0 / (2.0 * self.data + 1e-8))
                    self.creators[0].backward(self.grad * deriv, self)
                elif self.operation_on_creation and "sum" in self.operation_on_creation:
                    axis = int(self.operation_on_creation.split("_")[1])
                    self.creators[0].backward(self.grad.expand(axis, self.creators[0].data.shape[axis]), self)
                elif self.operation_on_creation and "expand" in self.operation_on_creation:
                    axis = int(self.operation_on_creation.split("_")[1])
                    self.creators[0].backward(self.grad.sum(axis), self)

    def __add__(self, other):
        if self.autograd and other.autograd:
            return Tensor(self.data + other.data, [self, other], "+", True)
        return Tensor(self.data + other.data)

    def __neg__(self):
        if self.autograd:
            return Tensor(self.data * -1, [self], "-1", True)
        return Tensor(self.data * -1)

    def __sub__(self, other):
        if self.autograd and other.autograd:
            return Tensor(self.data - other.data, [self, other], "-", True)
        return Tensor(self.data - other.data)

    def __mul__(self, other):
        if self.autograd and other.autograd:
            return Tensor(self.data * other.data, [self, other], "*", True)
        return Tensor(self.data * other.data)

    def dot(self, other):
        if self.autograd and other.autograd:
            return Tensor(self.data.dot(other.data), [self, other], "dot", True)
        return Tensor(self.data.dot(other.data))

    def transpose(self):
        if self.autograd:
            return Tensor(self.data.transpose(), [self], "transpose", True)
        return Tensor(self.data.transpose())

    def sigmoid(self):
        if self.autograd:
            return Tensor(1 / (1 + np.exp(-self.data)), [self], "sigmoid", True)
        return Tensor(1 / (1 + np.exp(-self.data)))

    def tanh(self):
        if self.autograd:
            return Tensor(np.tanh(self.data), [self], "tanh", True)
        return Tensor(np.tanh(self.data))

    def relu(self):
        if self.autograd:
            return Tensor(np.maximum(0, self.data), [self], "relu", True)
        return Tensor(np.maximum(0, self.data))

    def softmax(self):
        exp = np.exp(self.data - np.max(self.data, axis=1, keepdims=True))
        exp = exp / np.sum(exp, axis=1, keepdims=True)
        if self.autograd:
            return Tensor(exp, [self], "softmax", True)
        return Tensor(exp)

    # sqrt
    def sqrt(self):
        if self.autograd:
            return Tensor(np.sqrt(self.data), [self], "sqrt", True)
        return Tensor(np.sqrt(self.data))

    def sum(self, axis):
        if self.autograd:
            return Tensor(self.data.sum(axis), [self], "sum_" + str(axis), True)
        return Tensor(self.data.sum(axis))

    def expand(self, axis, count_copies):
        transpose = list(range(0, len(self.data.shape)))
        transpose.insert(axis, len(self.data.shape))
        expand_shape = list(self.data.shape) + [count_copies]
        expand_data = self.data.repeat(count_copies).reshape(expand_shape)
        expand_data = expand_data.transpose(transpose)
        if self.autograd:
            return Tensor(expand_data, [self], "expand_" + str(axis), True)
        return Tensor(expand_data)

    def __str__(self):
        return str(self.data.__str__())

    def __repr__(self):
        return str(self.data.__repr__())


class Layer(object):
    def __init__(self):
        self.parameters = []
    def get_parameters(self):
        return self.parameters

class Linear(Layer):
    def __init__(self, input_count, output_count):
        super().__init__()
        weight = np.random.randn(input_count, output_count) * np.sqrt(2.0 / input_count)
        self.weight = Tensor(weight, autograd=True)
        self.bias = Tensor(np.zeros(output_count), autograd=True)
        self.parameters.append(self.weight)
        self.parameters.append(self.bias)

    def forward(self, inp):
        return inp.dot(self.weight) + self.bias.expand(0, len(inp.data))

class Sequential(Layer):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers
    def add(self, layer):
        self.layers.append(layer)
    def forward(self, inp):
        for layer in self.layers:
            inp = layer.forward(inp)
        return inp
    def get_parameters(self):
        params = []
        for layer in self.layers:
            params += layer.get_parameters()
        return params

class Sigmoid(Layer):
    def forward(self, inp): return inp.sigmoid()

class Tanh(Layer):
    def forward(self, inp): return inp.tanh()

class Softmax(Layer):
    def forward(self, inp): return inp.softmax()

class MSELoss(Layer):
    def forward(self, prediction, true_prediction):
        return ((prediction - true_prediction) * (prediction - true_prediction)).sum(0)

# 1: Класс RMSE
class RMSELoss(Layer):
    def forward(self, prediction, true_prediction):
        diff = prediction - true_prediction
        sq_err = diff * diff
        sum_err = sq_err.sum(0)
        n = prediction.data.size
        scale = Tensor(np.ones_like(sum_err.data) / n, autograd=True)
        mean_err = sum_err * scale
        return mean_err.sqrt()


class SGD(object):
    def __init__(self, weights, learning_rate=0.01):
        self.weights = weights
        self.learning_rate = learning_rate
    def step(self):
        for weight in self.weights:
            if weight.grad is not None:
                weight.data -= self.learning_rate * weight.grad.data
                weight.grad.data *= 0


# 2 и 3: Перемножение 3 чисел (MSE vs RMSE)
print("2 и 3: Перемножение 3 чисел (MSE и RMSE)")

# Мультипликативный слой
class MultiplicativeLayer(Layer):
    def __init__(self):
        super().__init__()
        self.w1 = Tensor(np.random.uniform(0.8, 1.2, (1, 1)), autograd=True)
        self.w2 = Tensor(np.random.uniform(0.8, 1.2, (1, 1)), autograd=True)
        self.w3 = Tensor(np.random.uniform(0.8, 1.2, (1, 1)), autograd=True)
        self.w_out = Tensor(np.random.uniform(0.8, 1.2, (1, 1)), autograd=True)
        self.parameters = [self.w1, self.w2, self.w3, self.w_out]

    def forward(self, x, y, z):
        h1 = x * self.w1
        h2 = y * self.w2
        h3 = z * self.w3
        return h1 * h2 * h3 * self.w_out


def train_multiplication_network(loss_type="MSE"):
    np.random.seed(0)
    Tensor._id_counter = 0

    model = MultiplicativeLayer()
    sgd = SGD(model.get_parameters(), learning_rate=0.05)
    loss_fn = MSELoss() if loss_type == "MSE" else RMSELoss()

    SCALE_IN, SCALE_OUT = 10.0, 1000.0
    epochs = 3000

    for epoch in range(epochs):
        while True:
            vals = np.random.uniform(0.1, 10.0, 3)
            if not np.allclose(vals, [3, 5, 4]):
                break

        # Подаём данные как 2D тензоры формы (1,1), чтобы корректно работал sum(0)
        x = Tensor([[vals[0] / SCALE_IN]], autograd=True)
        y = Tensor([[vals[1] / SCALE_IN]], autograd=True)
        z = Tensor([[vals[2] / SCALE_IN]], autograd=True)
        target = Tensor([[(vals[0] * vals[1] * vals[2]) / SCALE_OUT]], autograd=True)

        prediction = model.forward(x, y, z)
        error = loss_fn.forward(prediction, target)

        error.backward(Tensor(np.ones_like(error.data)))
        sgd.step()

    # Проверка на (3, 5, 4)
    test_x = Tensor([[3.0 / SCALE_IN]], autograd=True)
    test_y = Tensor([[5.0 / SCALE_IN]], autograd=True)
    test_z = Tensor([[4.0 / SCALE_IN]], autograd=True)
    res = model.forward(test_x, test_y, test_z).data[0][0] * SCALE_OUT
    return res

res_mse = train_multiplication_network("MSE")
res_rmse = train_multiplication_network("RMSE")

print(f"\nРезультат с MSE:  {res_mse:.4f} (Ожидается 60)")
print(f"Результат с RMSE: {res_rmse:.4f} (Ожидается 60)")


# 4: Определение пола по весу и возрасту
print("\n4: Определение пола по весу и возрасту")

np.random.seed(42)
Tensor._id_counter = 0

num_samples = 200
male_weight = np.random.uniform(65, 100, num_samples // 2)
male_age = np.random.uniform(20, 60, num_samples // 2)
female_weight = np.random.uniform(45, 80, num_samples // 2)
female_age = np.random.uniform(20, 60, num_samples // 2)

weights_data = np.concatenate([male_weight, female_weight]).reshape(-1, 1)
ages_data = np.concatenate([male_age, female_age]).reshape(-1, 1)
X_data = np.hstack([weights_data, ages_data])

X_mean = X_data.mean(axis=0)
X_std = X_data.std(axis=0)
X_norm = (X_data - X_mean) / X_std

Y_data = np.vstack([
    np.tile([1, 0], (num_samples // 2, 1)),
    np.tile([0, 1], (num_samples // 2, 1))
])

inp = Tensor(X_norm, autograd=True)
true_predictions = Tensor(Y_data, autograd=True)

model_gender = Sequential([
    Linear(2, 16),
    Sigmoid(),
    Linear(16, 2),
    Softmax()
])

sgd = SGD(model_gender.get_parameters(), learning_rate=0.01)
loss = MSELoss()
epochs = 2000

print("Обучение сети классификации пола...")
for i in range(epochs):
    predictions = model_gender.forward(inp)
    error = loss.forward(predictions, true_predictions)
    error.backward(Tensor(np.ones_like(error.data)))
    sgd.step()
    if (i + 1) % 500 == 0:
        print(f"Эпоха {i+1:4d} | Ошибка: {error.data.sum():.6f}")

print("\nПроверка на тестовых примерах:")
test_cases = [
    ("Мужчина (85 кг, 30 лет)", [85, 30]),
    ("Женщина (55 кг, 25 лет)", [55, 25]),
]

for desc, features in test_cases:
    f_norm = (np.array(features) - X_mean) / X_std
    test_inp = Tensor(f_norm.reshape(1, -1), autograd=False)
    out = test_inp
    for layer in model_gender.layers:
        if isinstance(layer, Linear):
            out = Tensor(out.data.dot(layer.weight.data) + layer.bias.data)
        elif isinstance(layer, Sigmoid):
            out = Tensor(1 / (1 + np.exp(-out.data)))
        elif isinstance(layer, Softmax):
            exp_d = np.exp(out.data - np.max(out.data, axis=1, keepdims=True))
            out = Tensor(exp_d / np.sum(exp_d, axis=1, keepdims=True))
    probs = out.data[0]
    gender = "Мужской" if probs[0] > probs[1] else "Женский"
    print(f"{desc}: М={probs[0]:.4f}, Ж={probs[1]:.4f} -> {gender}")


# 5: Эксперименты с активациями и нейронами
print("5: Эксперименты с активациями и размером скрытого слоя")

def run_experiment(hidden_activation, output_activation, hidden_neurons, epochs=2000):
    np.random.seed(42)
    Tensor._id_counter = 0
    act_map = {"Sigmoid": Sigmoid, "Tanh": Tanh, "Softmax": Softmax}
    model = Sequential([
        Linear(2, hidden_neurons),
        act_map[hidden_activation](),
        Linear(hidden_neurons, 2),
        act_map[output_activation]()
    ])
    sgd = SGD(model.get_parameters(), learning_rate=0.01)
    loss = MSELoss()
    inp_t = Tensor(X_norm, autograd=True)
    true_t = Tensor(Y_data, autograd=True)
    final_error = 0
    for i in range(epochs):
        preds = model.forward(inp_t)
        err = loss.forward(preds, true_t)
        err.backward(Tensor(np.ones_like(err.data)))
        sgd.step()
        final_error = err.data.sum()
    return final_error

print("\n1. Сравнение функций активации (скрытый слой = 16):")
print("-" * 60)
for hid_act, out_act in [("Sigmoid", "Softmax"), ("Tanh", "Softmax"), ("Sigmoid", "Sigmoid"), ("Tanh", "Sigmoid")]:
    err = run_experiment(hid_act, out_act, 16)
    print(f"Скрытый: {hid_act:7s} | Выход: {out_act:7s} | Ошибка: {err:.6f}")

print("\n2. Подбор количества нейронов (Sigmoid + Softmax):")
print("-" * 60)
for n in [4, 8, 16, 32, 64]:
    err = run_experiment("Sigmoid", "Softmax", n)
    print(f"Нейронов: {n:3d} | Ошибка: {err:.6f}")
