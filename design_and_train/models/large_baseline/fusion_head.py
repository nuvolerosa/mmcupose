import tensorflow as tf
from tensorflow.keras import layers, Model

class SimpleKpFusionHead(tf.keras.Model):
    def __init__(self, channels = [128, 128, 48]):
        super().__init__()
        self.channels       = channels
        self.fusion_layers  = []
        
        for i in range(len(channels) - 1):
            self.fusion_layers.append(layers.Dense(channels[i+1]))
            if i != len(channels) - 2:
                self.fusion_layers.append(layers.ReLU())
        
        # Wrap layers as a Sequential for convenience
        self.fusion_net = tf.keras.Sequential(self.fusion_layers)
    
    def call(self, g_vec, a_vec, training = False):
        x   = tf.concat([g_vec, a_vec], axis = -1)
        x   = self.fusion_net(x, training = training)
        return x
