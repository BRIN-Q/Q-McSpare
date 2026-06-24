import tensorflow as tf

def standard_block(x):
    x = BeamSplitLayer()(x)
    x = SqueezeLayer()(x)
    x = BeamSplitLayer()(x)
    x = DisplaceLayer()(x)
    x = SingleCubicLayer(True)(x)
    return x

def power_series_block(x):
    x = PowerSeriesLayer(True)(x)
    x = BeamSplitLayer()(x)
    x = SqueezeLayer()(x)
    x = BeamSplitLayer()(x)
    x = DisplaceLayer()(x)
    x = SingleCubicLayer()(x)
    x = BeamSplitLayer()(x)
    x = SqueezeLayer()(x)
    x = BeamSplitLayer()(x)
    x = DisplaceLayer()(x)
    return x

power_n_degree = 1
def power_n_block(x):
    global power_n_degree
    while power_n_degree < 10000000:
        print("power_n_degree", power_n_degree)
        if power_n_degree == 1:
            x = BeamSplitLayer()(x)
            x = SqueezeLayer()(x)
            x = BeamSplitLayer()(x)
            x = DisplaceLayer()(x)
        x = SinglePowerLayer(power_n_degree, True)(x)
        power_n_degree += 1
        return x

def curve_fitting_block(x):
    x = BeamSplitLayerCF()(x)
    x = RotateLayer()(x)
    x = SqueezeLayer()(x)
    x = RotateLayer()(x)
    x = BeamSplitLayerCF()(x)
    x = DisplaceLayer()(x)
    x = SingleCubicLayer(True)(x)
    return x

def create_model(n_sample, n_part, n_dim, block_func, block_repetition):
    """
    Instantiates a tf.keras.Model used as the series of unitary transformations (Gamma) in ERMC.
    
    Args:
        n_sample (int): NSample, the number of samples.
        n_part (int): NPart, the number of particless.
        n_dim (int): NDim, the number of dimensions.
        block_func (int): The ERMC block to be repeated.
        block_repetition (int): The repetition count of the ERMC block.
    
    Returns:
        CustomLoss: A tf.keras.Model used as the series of unitary transformations (Gamma) in ERMC.
    """
    inputs = tf.keras.layers.Input(shape=(n_part, n_dim, 2))

    if block_repetition == 0:
        raise Exception("Block Repetition is 0!")

    x = block_func(inputs)
    for _ in range(block_repetition - 1):
        x = block_func(x)

    model = tf.keras.Model(inputs, x, name="MyModel")

    return model

def create_model_curve_fitting(n_sample, n_part, n_dim, block_func, block_repetition):
    inputs = tf.keras.layers.Input(shape=(None, n_part, n_dim, 2))

    if block_repetition == 0:
        raise Exception("Block Repetition is 0!")

    x = block_func(inputs)
    for _ in range(block_repetition - 1):
        x = block_func(x)

    model = tf.keras.Model(inputs, x, name="MyModel")

    return model

def create_model_ermc_vmc(n_sample, n_part, n_dim, value):
    inputs = tf.keras.layers.Input(shape=(n_part, n_dim, 2))

    x = SqueezeLayer(trainable=False, values=value)(inputs)

    model = tf.keras.Model(inputs, x, name="MyModel")

    return model

class SqueezeLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SqueezeLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        initializer = None
        if self.values_ is not None:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name="squeeze",
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        squeeze_ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        exp_neg_ermc_weights = tf.exp(-1 * squeeze_ermc_weights)
        exp_pos_ermc_weights = tf.exp(squeeze_ermc_weights)
        
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        updated_input_0 = input_0 * exp_neg_ermc_weights
        updated_input_1 = input_1 * exp_pos_ermc_weights
        
        updated_inputs = tf.stack([updated_input_0, updated_input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(SqueezeLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class DisplaceLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(DisplaceLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values


    def build(self, input_shape):
        initializer = None
        if self.values_ is not None:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name="displace",
                                    shape=[int(input_shape[-3]), int(input_shape[-2]), 2],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        ermc_weights_0 = ermc_weights[..., 0]
        ermc_weights_1 = ermc_weights[..., 1]
        
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        updated_input_0 = input_0 + ermc_weights_0
        updated_input_1 = input_1 + ermc_weights_1
        
        updated_inputs = tf.stack([updated_input_0, updated_input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(DisplaceLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class RotateLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(RotateLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        initializer = None
        if self.values_ is not None:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name="rotate",
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        sin_phi = tf.sin(ermc_weights)
        cos_phi = tf.cos(ermc_weights)
        
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        updated_input_0 = cos_phi * input_0 + sin_phi * input_1
        updated_input_1 = - sin_phi * input_0 + cos_phi * input_1
        
        updated_inputs = tf.stack([updated_input_0, updated_input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(RotateLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class BeamSplitLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(BeamSplitLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        initializer = None
        if self.values_ is not None:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name="beamsplit",
                                    shape=[int(int(input_shape[-3]) * int(input_shape[-2]) * (int(input_shape[-3]) * int(input_shape[-2]) + 1) / 2)],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        sin_theta = tf.sin(ermc_weights)
        cos_theta = tf.cos(ermc_weights)
        
        input_0 = tf.transpose(inputs[..., 0], [1, 2, 0])
        input_1 = tf.transpose(inputs[..., 1], [1, 2, 0])

        for j in range(inputs.shape[1] * inputs.shape[2]):
            for i in range(j):
                i_part = tf.cast((tf.math.floor(i / inputs.shape[2])), tf.int32)
                i_dim = tf.cast((i % inputs.shape[2]), tf.int32)

                j_part = tf.cast((tf.math.floor(j / inputs.shape[2])), tf.int32)
                j_dim = tf.cast((j % inputs.shape[2]), tf.int32)

                param_index = tf.cast((j * (j - 1) / 2) + i, tf.int32)

                temp0i = cos_theta[param_index] * input_0[i_part, i_dim] - sin_theta[param_index] * input_0[j_part, j_dim]
                temp0j = sin_theta[param_index] * input_0[i_part, i_dim] + cos_theta[param_index] * input_0[j_part, j_dim]
                temp1i = cos_theta[param_index] * input_1[i_part, i_dim] - sin_theta[param_index] * input_1[j_part, j_dim]
                temp1j = sin_theta[param_index] * input_1[i_part, i_dim] + cos_theta[param_index] * input_1[j_part, j_dim]

                input_0 = tf.tensor_scatter_nd_update(input_0, [[i_part, i_dim]], [temp0i])
                input_0 = tf.tensor_scatter_nd_update(input_0, [[j_part, j_dim]], [temp0j])

                input_1 = tf.tensor_scatter_nd_update(input_1, [[i_part, i_dim]], [temp1i])
                input_1 = tf.tensor_scatter_nd_update(input_1, [[j_part, j_dim]], [temp1j])

        input_0 = tf.transpose(input_0, [2, 0, 1])
        input_1 = tf.transpose(input_1, [2, 0, 1])
        
        updated_inputs = tf.stack([input_0, input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(BeamSplitLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class BeamSplitLayerCF(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(BeamSplitLayerCF, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        initializer = None
        if self.values_ is not None:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name="beamsplit",
                                    shape=[int(int(input_shape[-3]) * int(input_shape[-2]) * (int(input_shape[-3]) * int(input_shape[-2]) + 1) / 2)],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        sin_theta = tf.sin(ermc_weights)
        cos_theta = tf.cos(ermc_weights)
        
        input_0 = tf.transpose(inputs[..., 0], [2, 3, 0, 1])
        input_1 = tf.transpose(inputs[..., 1], [2, 3, 0, 1])

        for j in range(inputs.shape[2] * inputs.shape[3]):
            for i in range(j):
                i_part = tf.cast((tf.math.floor(i / inputs.shape[3])), tf.int32)
                i_dim = tf.cast((i % inputs.shape[3]), tf.int32)

                j_part = tf.cast((tf.math.floor(j / inputs.shape[3])), tf.int32)
                j_dim = tf.cast((j % inputs.shape[3]), tf.int32)

                param_index = tf.cast((j * (j - 1) / 2) + i, tf.int32)

                temp0i = cos_theta[param_index] * input_0[i_part, i_dim] - sin_theta[param_index] * input_0[j_part, j_dim]
                temp0j = sin_theta[param_index] * input_0[i_part, i_dim] + cos_theta[param_index] * input_0[j_part, j_dim]
                temp1i = cos_theta[param_index] * input_1[i_part, i_dim] - sin_theta[param_index] * input_1[j_part, j_dim]
                temp1j = sin_theta[param_index] * input_1[i_part, i_dim] + cos_theta[param_index] * input_1[j_part, j_dim]

                input_0 = tf.tensor_scatter_nd_update(input_0, [[i_part, i_dim]], [temp0i])
                input_0 = tf.tensor_scatter_nd_update(input_0, [[j_part, j_dim]], [temp0j])

                input_1 = tf.tensor_scatter_nd_update(input_1, [[i_part, i_dim]], [temp1i])
                input_1 = tf.tensor_scatter_nd_update(input_1, [[j_part, j_dim]], [temp1j])

        input_0 = tf.transpose(input_0, [2, 3, 0, 1])
        input_1 = tf.transpose(input_1, [2, 3, 0, 1])
        
        updated_inputs = tf.stack([input_0, input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(BeamSplitLayerCF, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class SingleCubicLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SingleCubicLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlecubic"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        updated_input_1 = input_1 + ermc_weights * (input_0 ** 2)
        
        updated_inputs = tf.stack([input_0, updated_input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(SingleCubicLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class SinglePowerLayer(tf.keras.layers.Layer):
    def __init__(self, degree, trainable=True, values=None, **kwargs):
        super(SinglePowerLayer, self).__init__(**kwargs)
        self.degree_ = degree
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlepower"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.degree_weight = self.add_weight(trainable = False,
                                            name="degree",
                                            shape=[1],
                                            initializer=tf.keras.initializers.Constant(self.degree_))
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        degree = self.degree_weight

        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        updated_input_1 = input_1 + ermc_weights * (input_0 ** degree)
        
        updated_inputs = tf.stack([input_0, updated_input_1], axis=-1)
        
        return updated_inputs

    def get_config(self):
        config = super(SinglePowerLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

class SinglePolynomialLayer(tf.keras.layers.Layer):
    def __init__(self, degree=1, trainable=True, values=None, **kwargs):
        super(SinglePolynomialLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values
        self.degree_ = 1

    def build(self, input_shape):
        name = "singlepolynomial"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.singlepolynomial_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        singlepolynomial_ermc_weights = self.singlepolynomial_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_1 = input_1 + singlepolynomial_ermc_weights * (input_0 ** self.degree_)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([input_0, updated_input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs



class SigmoidLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SigmoidLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "sigmoid"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.sigmoid_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        sigmoid_ermc_weights = self.sigmoid_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_1 = input_1 + (1.0 / (1.0 + tf.exp(-sigmoid_ermc_weights * input_0)))
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([input_0, updated_input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs


class TanhLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(TanhLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "tanh"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.tanh_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        tanh_ermc_weights = self.tanh_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_1 = input_1 + tf.tanh(tanh_ermc_weights * input_0)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([input_0, updated_input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs



class SingleCuberootPositionLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SingleCuberootPositionLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlecuberootposition"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.singlecuberootposition_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)
        
        # self.singlecubicposition_ermc_weights_2 = self.add_weight(trainable = self.trainable_,
        #                             name=name,
        #                             shape=[int(input_shape[-3]), int(input_shape[-2])],
        #                             initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        singlecuberootposition_ermc_weights = self.singlecuberootposition_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        #singlecubicposition_ermc_weights_2 = self.singlecubicposition_ermc_weights_2  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_0 = singlecuberootposition_ermc_weights * (tf.experimental.numpy.cbrt(input_0))# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([updated_input_0, input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs


class SingleReciprocalPositionLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SingleReciprocalPositionLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlereciprocalposition"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.singlereciprocalposition_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)
        
        # self.singlecubicposition_ermc_weights_2 = self.add_weight(trainable = self.trainable_,
        #                             name=name,
        #                             shape=[int(input_shape[-3]), int(input_shape[-2])],
        #                             initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        singlereciprocalposition_ermc_weights = self.singlereciprocalposition_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        #singlecubicposition_ermc_weights_2 = self.singlecubicposition_ermc_weights_2  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_0 = singlereciprocalposition_ermc_weights * (1.0 / input_0)# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([updated_input_0, input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs


class SingleCubicPositionLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SingleCubicPositionLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlecubicposition"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.singlecubicposition_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer)
        
        # self.singlecubicposition_ermc_weights_2 = self.add_weight(trainable = self.trainable_,
        #                             name=name,
        #                             shape=[int(input_shape[-3]), int(input_shape[-2])],
        #                             initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        singlecubicposition_ermc_weights = self.singlecubicposition_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        #singlecubicposition_ermc_weights_2 = self.singlecubicposition_ermc_weights_2  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        updated_input_0 = input_0 + singlecubicposition_ermc_weights * (input_0 ** 2)# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([updated_input_0, input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs
    


class SingleQuarticPositionLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(SingleQuarticPositionLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "singlequatricposition"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.singlequarticposition_ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer,
                                    constraint=tf.keras.constraints.NonNeg()
                                    )
        
        # self.singlecubicposition_ermc_weights_2 = self.add_weight(trainable = self.trainable_,
        #                             name=name,
        #                             shape=[int(input_shape[-3]), int(input_shape[-2])],
        #                             initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        singlequarticposition_ermc_weights = self.singlequarticposition_ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        #singlecubicposition_ermc_weights_2 = self.singlecubicposition_ermc_weights_2  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        #updated_input_0 = input_0 + singlequarticposition_ermc_weights * (input_0 ** 3)# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        #updated_input_0 = - (input_0 + singlequarticposition_ermc_weights * (input_0 ** 3))# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        updated_input_0 = singlequarticposition_ermc_weights * (input_0 ** 3)# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([updated_input_0, input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs
    


class TestLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(TestLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "test"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer,
                                    #constraint=tf.keras.constraints.NonNeg()
                                    )
        
        # self.singlecubicposition_ermc_weights_2 = self.add_weight(trainable = self.trainable_,
        #                             name=name,
        #                             shape=[int(input_shape[-3]), int(input_shape[-2])],
        #                             initializer=initializer)

    def call(self, inputs):
        # Extract squeeze ermc_weights and input tensor
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]
        #singlecubicposition_ermc_weights_2 = self.singlecubicposition_ermc_weights_2  # Shape: [num_samples, num_parts, num_dims]
        
        
        # Split the input tensor along the last dimension
        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        # Apply element-wise multiplication
        #updated_input_0 = input_0 + singlequarticposition_ermc_weights * (input_0 ** 3)# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        #updated_input_0 = - (input_0 + singlequarticposition_ermc_weights * (input_0 ** 3))# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        # updated_input_0 = 1.0 / (1.0 + tf.exp(-ermc_weights * input_0))# + singlecubicposition_ermc_weights_2 * (input_0 ** 3)
        # updated_input_0 = tf.tanh(ermc_weights * input_0)
        updated_input_0 = tf.sin(ermc_weights * input_0)
        
        # Concatenate the updated tensors back along the last dimension
        updated_inputs = tf.stack([updated_input_0, input_1], axis=-1)
        
        # Return the updated inputs wrapped in a list to match the input format
        return updated_inputs
    
class TestConstraint(tf.keras.constraints.Constraint):
    """Constrains weight tensors to be centered around `ref_value`."""

    def __init__(self):
        pass

    def __call__(self, w):
        return tf.math.maximum(-1.0, tf.math.minimum(1.0, w))

    def get_config(self):
        return {'ref_value': self.ref_value}

class PowerSeriesLayer(tf.keras.layers.Layer):
    def __init__(self, trainable=True, values=None, **kwargs):
        super(PowerSeriesLayer, self).__init__(**kwargs)
        self.trainable_= trainable
        self.values_ = values

    def build(self, input_shape):
        name = "test"
        if not self.trainable_:
            name = f"{name}-untrainable"
        initializer = None
        if self.values_ is None:
            initializer = tf.keras.initializers.Zeros()
        else:
            initializer = tf.keras.initializers.Constant(self.values_)
        self.ermc_weights = self.add_weight(trainable = self.trainable_,
                                    name=name,
                                    shape=[int(input_shape[-3]), int(input_shape[-2])],
                                    initializer=initializer,
                                    constraint=TestConstraint()
                                    )

    def call(self, inputs):
        ermc_weights = self.ermc_weights  # Shape: [num_samples, num_parts, num_dims]

        input_0 = inputs[..., 0]
        input_1 = inputs[..., 1]
        
        max_ = tf.reduce_max(tf.abs(input_0)) * 1.0 / 0.9
        # q -> e^-r q
        # e^-r = 1/max
        # e^r = max
        updated_input_0_ = input_0 * (1.0 / max_)
        updated_input_1_ = input_1 * max_

        updated_input_0__ = updated_input_0_ / (1.0 - updated_input_0_ * ermc_weights)
        updated_input_1__ = updated_input_1_ - 2 * updated_input_0_ * updated_input_1_ * ermc_weights + updated_input_0_ * updated_input_0_ * updated_input_1_ * ermc_weights * ermc_weights

        updated_inputs = tf.stack([updated_input_0__, updated_input_1__], axis=-1)
        
        return updated_inputs
    
    def get_config(self):
        config = super(PowerSeriesLayer, self).get_config()
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)