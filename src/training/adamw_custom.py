"""AdamW written by hand (brief, Milestone 2 section 2: "implement the update rule of one
of the five yourselves ... and show that it matches the library version").

Update rule at step t (g = gradient, theta = weights, lr = learning rate):

    1. weight decay (decoupled, applied to the weights, NOT added to the gradient)
           theta <- theta * (1 - lr * wd)
    2. moving averages of the gradient and of its square
           m <- beta1 * m + (1 - beta1) * g
           v <- beta2 * v + (1 - beta2) * g^2
    3. bias-corrected step size, then the Adam step
           alpha = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
           theta <- theta - alpha * m / (sqrt(v) + eps)

Step 3 is the form used by Keras, so the two agree up to float rounding. (Written
the other way, m_hat = m/(1-beta1^t), v_hat = v/(1-beta2^t), the epsilon is scaled
differently, which is a tiny approximation-level difference when eps is small.)

Two versions are provided:
    AdamWNumpy   plain NumPy, easiest to read and to check by hand
    CustomAdamW  a Keras optimizer built from the same rule, usable in model.compile()
Like keras.optimizers.AdamW (default settings) the decay is applied to every
variable, including biases and normalisation parameters.
"""
import numpy as np


class AdamWNumpy:
    """Readable reference implementation, one parameter array at a time."""

    def __init__(self, lr=1e-3, weight_decay=0.004, beta_1=0.9, beta_2=0.999, epsilon=1e-7):
        self.lr, self.wd = lr, weight_decay
        self.b1, self.b2, self.eps = beta_1, beta_2, epsilon
        self.t = 0
        self.m = None
        self.v = None

    def step(self, theta, grad):
        """Return the new parameters after one update (inputs are not modified)."""
        theta = np.asarray(theta, dtype=np.float64)
        grad = np.asarray(grad, dtype=np.float64)
        if self.m is None:
            self.m = np.zeros_like(theta)
            self.v = np.zeros_like(theta)
        self.t += 1
        theta = theta * (1.0 - self.lr * self.wd)                       # 1. decoupled weight decay
        self.m = self.b1 * self.m + (1.0 - self.b1) * grad               # 2. first moment
        self.v = self.b2 * self.v + (1.0 - self.b2) * grad ** 2          #    second moment
        alpha = self.lr * np.sqrt(1.0 - self.b2 ** self.t) / (1.0 - self.b1 ** self.t)  # 3.
        return theta - alpha * self.m / (np.sqrt(self.v) + self.eps)


def _make_keras_optimizer():
    import keras
    from keras import ops

    class CustomAdamW(keras.optimizers.Optimizer):
        """Keras optimizer implementing the AdamW rule above."""

        def __init__(self, learning_rate=1e-3, weight_decay=0.004, beta_1=0.9, beta_2=0.999,
                     epsilon=1e-7, name="custom_adamw", **kwargs):
            # weight_decay is NOT passed to the base class, and is stored under another name:
            # the base class applies its own decay whenever self.weight_decay is set, which
            # would decay the weights twice. Here the decay is done by hand in update_step.
            super().__init__(learning_rate=learning_rate, name=name, **kwargs)
            self.decay_rate = weight_decay
            self.beta_1, self.beta_2, self.epsilon = beta_1, beta_2, epsilon

        def build(self, var_list):
            if self.built:
                return
            super().build(var_list)
            self._m = [self.add_variable_from_reference(v, name="m") for v in var_list]
            self._v = [self.add_variable_from_reference(v, name="v") for v in var_list]

        def update_step(self, gradient, variable, learning_rate):
            dtype = variable.dtype
            lr = ops.cast(learning_rate, dtype)
            g = ops.cast(gradient, dtype)
            t = ops.cast(self.iterations + 1, dtype)                    # step number, starts at 1
            b1 = ops.cast(self.beta_1, dtype)
            b2 = ops.cast(self.beta_2, dtype)
            alpha = lr * ops.sqrt(1 - ops.power(b2, t)) / (1 - ops.power(b1, t))   # 3. step size
            idx = self._get_variable_index(variable)
            m, v = self._m[idx], self._v[idx]

            self.assign(variable, variable * (1 - lr * self.decay_rate))          # 1. decay
            self.assign_add(m, (g - m) * (1 - b1))                                  # 2. m
            self.assign_add(v, (ops.square(g) - v) * (1 - b2))                      #    v
            self.assign_sub(variable, m * alpha / (ops.sqrt(v) + self.epsilon))     # 3. update

        def get_config(self):
            config = super().get_config()
            config.update({"weight_decay": self.decay_rate, "beta_1": self.beta_1,
                           "beta_2": self.beta_2, "epsilon": self.epsilon})
            return config

    return CustomAdamW


def __getattr__(name):
    # CustomAdamW is built on first use so that importing this file does not need TensorFlow.
    if name == "CustomAdamW":
        cls = _make_keras_optimizer()
        globals()["CustomAdamW"] = cls
        return cls
    raise AttributeError(name)
