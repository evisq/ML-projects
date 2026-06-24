import numpy as np
from abc import ABC, abstractmethod
from interfaces import LearningRateSchedule, AbstractOptimizer, LinearRegressionInterface


# ===== Learning Rate Schedules =====
class ConstantLR(LearningRateSchedule):
    def __init__(self, lr: float):
        self.lr = lr

    def get_lr(self, iteration: int) -> float:
        return self.lr


class TimeDecayLR(LearningRateSchedule):
    def __init__(self, lambda_: float = 1.0):
        self.s0 = 1
        self.p = 0.5
        self.lambda_ = lambda_

    def get_lr(self, iteration: int) -> float:
        """
        returns: float, learning rate для iteration шага обучения
        """
        
        return self.lambda_ * (float(self.s0) / (self.s0 + iteration))**self.p


# ===== Base Optimizer =====
class BaseDescent(AbstractOptimizer, ABC):
    """
    Оптимизатор, имплементирующий градиентный спуск.
    Ответственен только за имплементацию общего алгоритма спуска.
    Все его составные части (learning rate, loss function+regularization) находятся вне зоны ответственности этого класса (см. Single Responsibility Principle).
    """
    def __init__(self, 
                 lr_schedule: LearningRateSchedule = TimeDecayLR(), 
                 tolerance: float = 1e-6,
                 max_iter: int = 1000
                ):
        self.lr_schedule = lr_schedule
        self.tolerance = tolerance
        self.max_iter = max_iter

        self.iteration = 0
        self.model: LinearRegressionInterface = None

    @abstractmethod
    def _update_weights(self) -> np.ndarray:
        """
        Вычисляет обновление согласно конкретному алгоритму и обновляет веса модели, перезаписывая её атрибут.
        Не имеет прямого доступа к вычислению градиента в точке, для подсчета вызывает model.compute_gradients.

        returns: np.ndarray, w_{k+1} - w_k
        """
        pass

    def _step(self) -> np.ndarray:
        """
        Проводит один полный шаг интеративного алгоритма градиентного спуска

        returns: np.ndarray, w_{k+1} - w_k
        """
        self.iteration += 1
        delta = self._update_weights()
        return delta

    def optimize(self) -> None:
        """
        Оркестрирует весь алгоритм градиентного спуска.
        """
        self.iteration = 0
        self.model.loss_history = [float(self.model.compute_loss())]

        for _ in range(self.max_iter):
            delta = self._step()
            self.model.loss_history.append(float(self.model.compute_loss()))
            if float(np.sum(delta**2)) < self.tolerance or np.any(np.isnan(delta)):
                break
        



# ===== Specific Optimizers =====
class VanillaGradientDescent(BaseDescent):
    def _update_weights(self) -> np.ndarray:
        gradient = self.model.compute_gradients()
        eta = self.lr_schedule.get_lr(self.iteration)
        self.model.w = self.model.w - gradient * eta
        return -gradient * eta


class StochasticGradientDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        batch_size = min(self.batch_size, self.model.X_train.shape[0])
        B = np.random.choice(self.model.X_train.shape[0], size=batch_size, replace=False)
        gradient = self.model.compute_gradients(self.model.X_train[B], self.model.y_train[B])
        eta = self.lr_schedule.get_lr(self.iteration)
        self.model.w = self.model.w - gradient * eta
        return -gradient * eta

class SAGDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_memory = None
        self.avg_grad = None
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train
        num_objects, num_features = X_train.shape

        if self.grad_memory is None:
            self.grad_memory = np.zeros(num_objects, dtype = float)
            self.avg_grad = np.zeros(num_features, dtype = float)

        batch_size = min(self.batch_size, self.model.X_train.shape[0])
        B = np.random.choice(X_train.shape[0], size=batch_size, replace=False)
        X_batch = X_train[B]
        y_batch = y_train[B]
        gradient_right = (X_batch @ self.model.w - y_batch)
        self.avg_grad = self.avg_grad + (2.0 / y_train.shape[0]) * X_batch.T @ (gradient_right - self.grad_memory[B])
        self.grad_memory[B] = gradient_right
        eta = self.lr_schedule.get_lr(self.iteration)
        self.model.w = self.model.w - self.avg_grad * eta
        return -self.avg_grad * eta
        
class MomentumDescent(BaseDescent):
    def __init__(self,  *args, alpha=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.velocity = None

    def _update_weights(self) -> np.ndarray:
        if self.velocity is None:
            self.velocity = np.zeros(self.model.X_train.shape[1], dtype=float)
        gradient = self.model.compute_gradients()
        eta = self.lr_schedule.get_lr(self.iteration - 1)
        self.velocity = self.alpha * self.velocity + eta * gradient
        self.model.w = self.model.w - self.velocity
        return -self.velocity

class Adam(BaseDescent):
    def __init__(self, *args, beta1=0.9, beta2=0.999, eps=1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def _update_weights(self) -> np.ndarray:
        if self.m is None:
            self.m = np.zeros(self.model.X_train.shape[1], dtype=float)
        if self.v is None:
            self.v = np.zeros(self.model.X_train.shape[1], dtype=float)
        gradient = self.model.compute_gradients()
        eta = self.lr_schedule.get_lr(self.iteration)
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        m = self.m/(1 - self.beta1**self.iteration)
        v = self.v/(1 - self.beta2**self.iteration)
        self.model.w = self.model.w - eta/(np.sqrt(v) + self.eps) * m
        return -eta/(np.sqrt(v) + self.eps) * m


# ===== Non-iterative Algorithms ====
class AnalyticSolutionOptimizer(AbstractOptimizer):
    """
    Универсальный дамми-класс для вызова аналитических решений 
    """
    def __init__(self):
        self.model = None
    

    def optimize(self) -> None:
        """
        Определяет аналитическое решение и назначает его весам модели.
        """
        self.model.w = self.model.loss_function.analytic_solution(self.model.X_train, self.model.y_train)
        self.model.loss_history = [float(self.model.compute_loss())]
        