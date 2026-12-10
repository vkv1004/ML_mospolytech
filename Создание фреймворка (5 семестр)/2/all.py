import numpy as np


class Tensor(object):
    # Статическая переменная для генерации уникальных ID
    _id_counter = 0

    def __init__(self, data, creators=None, operation_on_creation=None, autograd=False, id=None):
        self.data = np.array(data)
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

        # Регистрация текущего тензора как потомка у его создателей
        if creators is not None:
            for creator in creators:
                if self.id not in creator.children:
                    creator.children[self.id] = 1
                else:
                    creator.children[self.id] += 1

    def check_grads_from_children(self):
        """Возвращает True, когда градиенты от всех дочерних элементов получены"""
        for child_id in self.children:
            if self.children[child_id] != 0:
                return False
        return True

    def backward(self, grad=None, grad_origin=None):
        if self.autograd:
            # Если градиент не передан (корневой узел), создаем единичный градиент
            if grad is None:
                grad = Tensor(np.ones_like(self.data))

            # Учет градиентов от всех путей (ветвей вычислений)
            if grad_origin is not None:
                if grad_origin.id in self.children and self.children[grad_origin.id] > 0:
                    self.children[grad_origin.id] -= 1

            # Накопление градиента
            if self.grad is None:
                self.grad = grad
            else:
                self.grad = Tensor(self.grad.data + grad.data)

            # Проверяем, получены ли градиенты от всех потомков, прежде чем идти дальше назад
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

    # === Арифметические операции ===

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

    def __str__(self):
        return str(self.data.__str__())


# Примеры проверки операций

def reset_ids():
    Tensor._id_counter = 0


# 1. Отрицание
reset_ids()
a_1 = Tensor([1, 2, 3], autograd=True)
a_neg = -a_1
a_neg.backward(Tensor([4, 5, 6]))
print(f"Градиент a_1 (ожидаемый [-4 -5 -6]): {a_1.grad}\n")


# 2. Вычитание
reset_ids()
b_1 = Tensor([10, 20, 30], autograd=True)
b_2 = Tensor([1, 2, 3], autograd=True)
b_sub = b_1 - b_2
b_sub.backward(Tensor([4, 5, 3]))
print(f"Градиент b_1 (ожидаемый [4 5 3]):   {b_1.grad}")
print(f"Градиент b_2 (ожидаемый [-4 -5 -3]): {b_2.grad}\n")


# 3. Умножение
reset_ids()
c_1 = Tensor([1, 2, 3], autograd=True)
c_2 = Tensor([4, 5, 6], autograd=True)
c_mult = c_1 * c_2
c_mult.backward(Tensor([4, 5, 3]))
print(f"Градиент c_1 (ожидаемый [16 25 18]): {c_1.grad}")
print(f"Градиент c_2 (ожидаемый [4 10 9]):   {c_2.grad}\n")


# 4. Сложение
reset_ids()
d_1 = Tensor([1, 2, 3], autograd=True)
d_2 = Tensor([1, 2, 3], autograd=True)
d_3 = Tensor([1, 2, 3], autograd=True)
d_add_1 = d_1 + d_2
d_add_2 = d_2 + d_3
d_add_3 = d_add_1 + d_add_2
d_add_3.backward(Tensor([4, 5, 3]))
print(f"Градиент d_1 (ожидаемый [4 5 3]):   {d_1.grad}")
print(f"Градиент d_2 (ожидаемый [8 10 6]):  {d_2.grad}")
print(f"Градиент d_3 (ожидаемый [4 5 3]):   {d_3.grad}")
