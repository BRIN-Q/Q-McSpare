import numpy as np
import tensorflow as tf

import sys
import datetime
import time

from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()

import pickle

from MonteCarlo import Sample
from QuantumSystem import Hamiltonian, Psi


import uuid

class TimeHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.start_time = None
        self.train_time = 0

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        self.train_time += epoch_time
        logs['epoch_time'] = epoch_time

    def on_train_end(self, logs=None):
        logs['train_time'] = self.train_time


class CustomLoss(tf.keras.Loss):
    def __init__(self, loss_fn_, **kwargs):
        super(CustomLoss, self).__init__(**kwargs)
        self.loss_fn_ = loss_fn_
    
    def call(self, y_true, y_pred):
        return tf.reduce_mean(self.loss_fn_(y_true, y_pred))
    
    def get_config(self):
        """
        Returns the configuration of the loss function.
        
        Returns:
            dict: Configuration of the loss function.
        """
        config = super(CustomLoss, self).get_config()
        
        # Handle known loss functions from tf.keras.losses
        if isinstance(self.loss_fn_, str):
            loss_fn_config = self.loss_fn_
        elif callable(self.loss_fn_):
            try:
                # Check if it's a Keras loss function (like 'mean_squared_error', etc.)
                loss_fn_config = tf.keras.losses.serialize(self.loss_fn_)
            except Exception as e:
                raise ValueError(f"Unable to serialize loss function {self.loss_fn_}: {e}")
        else:
            raise ValueError(f"Unsupported loss function type: {type(self.loss_fn_)}")
        
        config.update({
            'loss_fn_': loss_fn_config
        })
        return config

    @classmethod
    def from_config(cls, config):
        """
        Instantiates a CustomLoss from its configuration.
        
        Args:
            config (dict): Configuration dictionary.
        
        Returns:
            CustomLoss: A new instance of the CustomLoss.
        """
        # Deserialize the loss function from its serialized form
        loss_fn_config = config.pop('loss_fn_')
        
        # Handle known loss functions or serialized loss functions
        if isinstance(loss_fn_config, str):
            loss_fn_ = tf.keras.losses.get(loss_fn_config)
        elif isinstance(loss_fn_config, dict):
            loss_fn_ = tf.keras.losses.deserialize(loss_fn_config)
        else:
            raise ValueError(f"Unsupported loss function config type: {type(loss_fn_config)}")
        
        return cls(loss_fn_=loss_fn_, **config)


class ERMCResult:
    """
    A class containing the result data of ERMC. It is automatically constructed after ERMC.Run() finishes.
    """

    def __init__(self, 
                 ermc_uuid: bytes,
                 q_prime: np.ndarray,
                 p_prime: np.ndarray,
                 s_prime: np.ndarray,
                 energy: np.ndarray,
                 history_batch: tf.keras.callbacks.History,
                 history_full: tf.keras.callbacks.History,
                 ):
        """
        Args:
            ermc_uuid (uuid): The UUID of the ERMC instance.
            q_prime (np.ndarray): Ensemble of ERMC-transformed positions of shape (NSample, NPart, NDim).
            p_prime (np.ndarray): Ensemble of ERMC-transformed momenta of shape (NSample, NPart, NDim).
            s_prime (np.ndarray): Ensemble of Xi of shape (NSample,).
            energy (np.ndarray): Ensemble of Epistemically-Restricted Local Energy of shape (NSample, NPart, NDim).
            history_batch (history): History of the batch training, consisting of the ER energy and training time.
            history_full (history): History of the full-sample training, consisting of the ER energy and training time.
        """
        
        self.ermc_uuid = ermc_uuid
        self.q_prime = q_prime
        self.p_prime = p_prime
        self.s_prime = s_prime
        self.energy = energy
        self.history_batch = history_batch
        self.history_full = history_full
        
class ERMC:
    """
    The wrapper class for the ERMC algorithm.
    """
    def __init__(self, 
                 sample: Sample,
                 psi: Psi,
                 hamiltonian: Hamiltonian,
                 model: tf.keras.Model,
                 description: str = "",
                 ):
        """
        Initializes the ERMC instance.
        
        Args:
            sample (Sample): A Sample data containing the positions, momenta, and xi, obtained from the Metropolis-Hastings algorithm (MonteCarlo class).
            psi (Psi): A wavefunction used as the initial ansatz for ERMC. Must be the same wavefunction used to perform sampling.
            hamiltonian (Hamiltonian): A Hamiltonian (or observable) of interest, which we are trying to find the ground state energy of.
            model (tf.keras.Model): A TensorFlow model that consists of only layers in the ERMCLayers.py file. Can be constructed using create_model().
            description (str): A string description of the algorithm. One such example: '{ermc_block_}-{ermc_block_repetition_}-{hamiltonian_}-{psi_}-{xi_distribution_}-{n_sample}-{n_part}-{n_dim}-{experiment}'
        """
        self.sample = sample
        self.psi = psi
        self.hamiltonian = hamiltonian
        self.model = model
        self.description = description
        self.ermc_result = None

        self.uuid = uuid.uuid4().bytes
        

    def Run(self, use_batch = True):
        """
        Executes the ERMC algorithm. Saves the result in self.ermc_result

        Args:
            use_batch (bool): A boolean indicating whether to perform batch training or not. Default to True.
        """
        q = self.sample.q
        p = self.sample.p
        s = self.sample.s

        data = np.array(np.stack((q, p), axis=-1))
        y = np.array([0.0] * q.shape[0])



        hamiltonian_function = self.hamiltonian.hamiltonian_function
        loss = CustomLoss(hamiltonian_function)

            
        time_callback = TimeHistory()
        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=5, min_delta=1e-5)
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        self.model.compile(optimizer=optimizer, loss=loss)
        if use_batch is True:
            epochs_batch = 100000
        else:
            epochs_batch = 0
        history_batch = self.model.fit(data, y, epochs=epochs_batch, batch_size=int(min(1000, data.shape[0])), verbose=1, callbacks=[early_stopping, time_callback])

        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=5, min_delta=1e-5)
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
        self.model.compile(optimizer=optimizer, loss=loss)
        history_full = self.model.fit(data, y, epochs=100000, batch_size=int(data.shape[0]), verbose=1, callbacks=[early_stopping, time_callback])

        pred = self.model.predict(data, batch_size=data.shape[0])
        E_l = self.hamiltonian.hamiltonian_function(y, tf.cast(pred, tf.float64))

        
        q_prime = pred[:, :, :, 0]
        p_prime = pred[:, :, :, 1]
        s_prime = s

        self.ermc_result = ERMCResult(self.uuid, q_prime, p_prime, s_prime, E_l, history_batch, history_full)
