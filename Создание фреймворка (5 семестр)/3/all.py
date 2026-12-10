import numpy as np


class Tensor(object):
    # Статическая переменная для генерации уникальных ID
    _id_counter = 0

    def __init__(self, data, creators=None, operation_on_creation=None, autograd=False, id=None):
        self.data = np.array(data, dtype=np.float64)
        self.creators = creators
        self.operation_on_creation = operation_on_creation
        self.grad = None
        self.autograd = autograd

        # Генерация ID через статическую переменную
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

                # === ЗАДАНИЕ 1: Обратное распространение для ReLU ===
                elif self.operation_on_creation == "relu":
                    # Производная ReLU: 1 если x > 0, иначе 0
                    relu_grad = Tensor((self.creators[0].data > 0).astype(np.float64))
                    self.creators[0].backward(self.grad * relu_grad, self)

                elif self.operation_on_creation and "sum" in self.operation_on_creation:
                    axis = int(self.operation_on_creation.split("_")[1])
                    self.creators[0].backward(self.grad.expand(axis, self.creators[0].data.shape[axis]), self)

                elif self.operation_on_creation and "expand" in self.operation_on_creation:
                    axis = int(self.operation_on_creation.split("_")[1])
                    self.creators[0].backward(self.grad.sum(axis), self)

    # Арифметические операции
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

    # Матричные операции
    def dot(self, other):
        if self.autograd and other.autograd:
            return Tensor(self.data.dot(other.data), [self, other], "dot", True)
        return Tensor(self.data.dot(other.data))

    def transpose(self):
        if self.autograd:
            return Tensor(self.data.transpose(), [self], "transpose", True)
        return Tensor(self.data.transpose())

    # Функции активаци
    def sigmoid(self):
        if self.autograd:
            return Tensor(1 / (1 + np.exp(-self.data)), [self], "sigmoid", True)
        return Tensor(1 / (1 + np.exp(-self.data)))

    def tanh(self):
        if self.autograd:
            return Tensor(np.tanh(self.data), [self], "tanh", True)
        return Tensor(np.tanh(self.data))

    # 1
    def relu(self):
        if self.autograd:
            return Tensor(np.maximum(0, self.data), [self], "relu", True)
        return Tensor(np.maximum(0, self.data))

    # Суммирование и расширение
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


# Класс SGD
class SGD(object):
    def __init__(self, weights, learning_rate=0.01):
        self.weights = weights
        self.learning_rate = learning_rate

    def step(self):
        for weight in self.weights:
            weight.data -= self.learning_rate * weight.grad.data
            weight.grad.data *= 0


# 2: Проверка правильности работы функции ReLU
Tensor._id_counter = 0
x_relu = Tensor([-3, -1, 0, 2, 5], autograd=True)
y_relu = x_relu.relu()

print(f"Входные данные:      {x_relu}")
print(f"Результат ReLU:      {y_relu} (Ожидается: [0 0 0 2 5])")

y_relu.backward(Tensor([1, 1, 1, 1, 1]))
print(f"Градиент по входу:   {x_relu.grad} (Ожидается: [0 0 0 1 1])\n")


# ЗАДАНИЯ 3 и 4: Нейросеть для перемножения 3 входных чисел
np.random.seed(0)
Tensor._id_counter = 0


w1 = Tensor(np.random.uniform(0.8, 1.2, 1), autograd=True)
w2 = Tensor(np.random.uniform(0.8, 1.2, 1), autograd=True)
w3 = Tensor(np.random.uniform(0.8, 1.2, 1), autograd=True)
w_out = Tensor(np.random.uniform(0.8, 1.2, 1), autograd=True)

weights = [w1, w2, w3, w_out]
sgd = SGD(weights, learning_rate=0.05)

# Нормализация данных для стабильного обучения
SCALE_IN = 10.0
SCALE_OUT = 1000.0

num_epochs = 3000

print("Начало обучения (на случайных числах, НЕ равных 3, 5, 4)...")

for epoch in range(num_epochs):
    # Генерируем случайную тройку чисел из диапазона [0.1, 10]
    while True:
        vals = np.random.uniform(0.1, 10.0, 3)
        # Гарантируем, что это не тестовая тройка (3, 5, 4)
        if not np.allclose(vals, [3, 5, 4]):
            break

    x_raw, y_raw, z_raw = vals
    target_raw = x_raw * y_raw * z_raw

    # Нормализуем данные
    x = Tensor([x_raw / SCALE_IN], autograd=True)
    y = Tensor([y_raw / SCALE_IN], autograd=True)
    z = Tensor([z_raw / SCALE_IN], autograd=True)
    target = Tensor([target_raw / SCALE_OUT], autograd=True)

    # Прямое распространение
    h1 = x * w1
    h2 = y * w2
    h3 = z * w3
    prediction = h1 * h2 * h3 * w_out

    # Ошибка
    error = (prediction - target) * (prediction - target)

    # Обратное распространение
    error.backward(Tensor(np.ones_like(error.data)))

    # Обновление весов
    sgd.step()

    if (epoch + 1) % 500 == 0:
        print(f"Эпоха {epoch + 1:4d} | Ошибка: {error.data[0]:.8f}")

# 4: Проверка на входе (3, 5, 4)
print("\n" + "=" * 60)
print("Проверка на входных данных (3, 5, 4):")

test_x = Tensor([3.0 / SCALE_IN], autograd=True)
test_y = Tensor([5.0 / SCALE_IN], autograd=True)
test_z = Tensor([4.0 / SCALE_IN], autograd=True)

# Прямое распространение обученной сети
test_h1 = test_x * w1
test_h2 = test_y * w2
test_h3 = test_z * w3
test_prediction = test_h1 * test_h2 * test_h3 * w_out

# Денормализация результата
result = test_prediction.data[0] * SCALE_OUT

print(f"Ожидаемый результат:  60.0")
print(f"Результат нейросети:  {result:.4f}")
print(f"\nОбученные веса сети:")
print(f"  w1 = {w1.data[0]:.6f}")
print(f"  w2 = {w2.data[0]:.6f}")
print(f"  w3 = {w3.data[0]:.6f}")
print(f"  w_out = {w_out.data[0]:.6f}")
