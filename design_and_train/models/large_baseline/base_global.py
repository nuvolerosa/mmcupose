import tensorflow as tf
from tensorflow.keras import layers, Model

# -------------------------
# BasePointNet
# -------------------------
class BasePointNet(tf.keras.Model):
    def __init__(self, channels=[6, 8, 16, 24], kernel_size = 1, concat_channels: int | None = None):
        super().__init__()
        self.channels       = channels
        self.kernel_size    = kernel_size
        # Residual concat of the first spatial/raw channels (xyz[+R] when present).
        self.concat_channels    = (
            min(4, channels[0]) if concat_channels is None else concat_channels
        )
        
        self.conv1  = layers.Conv1D(channels[1], kernel_size, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(channels[2], kernel_size, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(channels[3], kernel_size, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()
        
    def call(self, pcd, training=False):
        # pcd: [B*T, N, C]
        x   = pcd
        x   = self.relu(self.bn1(self.conv1(x), training=training))
        x   = self.relu(self.bn2(self.conv2(x), training=training))
        x   = self.relu(self.bn3(self.conv3(x), training=training))
        x   = tf.concat([pcd[:, :, : self.concat_channels], x], axis=-1)
        return x

# -------------------------
# GlobalPointNet
# -------------------------
class GlobalPointNet(tf.keras.Model):
    def __init__(self, channels=[28, 32, 48, 64], kernel_size=1):
        super().__init__()
        self.channels       = channels
        self.kernel_size    = kernel_size
        
        self.conv1  = layers.Conv1D(channels[1], kernel_size, activation=None)
        self.bn1    = layers.BatchNormalization()
        self.conv2  = layers.Conv1D(channels[2], kernel_size, activation=None)
        self.bn2    = layers.BatchNormalization()
        self.conv3  = layers.Conv1D(channels[3], kernel_size, activation=None)
        self.bn3    = layers.BatchNormalization()
        self.relu   = layers.ReLU()
        
        self.attn       = layers.Dense(1)
        self.softmax    = layers.Softmax(axis=1)
        
    def call(self, x, training=False):
        x               = self.relu(self.bn1(self.conv1(x), training=training))
        x               = self.relu(self.bn2(self.conv2(x), training=training))
        x               = self.relu(self.bn3(self.conv3(x), training=training))   
        attn_weights    = self.softmax(self.attn(x))                   
        attn_vec        = tf.reduce_sum(attn_weights * x, axis=1)          
        return attn_vec

# -------------------------
# GlobalRNN
# -------------------------
class GlobalRNN(tf.keras.Model):
    def __init__(self, 
                hidden_size=64, 
                num_layers=3, 
                dropout=0.1, 
                fc_channels=[64,16,2], 
                learnable_init_state=False):
        super().__init__()
        self.hidden_size            = hidden_size
        self.num_layers             = num_layers
        self.learnable_init_state   = learnable_init_state
        
        # staked learnable layers
        self.lstm_layers    = []
        for i in range(num_layers):
            return_sequences    = True  
            lstm_layer          = layers.LSTM(hidden_size, return_sequences = True, dropout = dropout)
            self.lstm_layers.append(lstm_layer)
        # fully connected layers
        self.fc1    = layers.Dense(fc_channels[1], activation='relu')
        self.fc2    = layers.Dense(fc_channels[2])
    
    def call(self, x, training = False, batch_size = 1):

        # Compute LSTM stack
        for lstm in self.lstm_layers:
            # compute the output and the final c0 and h0
            out = lstm(x, training=training)
            x   = out
        # output
        g_vec   = out
        out     = self.fc1(out)
        g_loc   = self.fc2(out)
        return g_vec, g_loc

# -------------------------
# GlobalModule
# -------------------------
class GlobalModule(tf.keras.Model):
    def __init__(self, global_module_cfg):
        super().__init__()

        self.gpointnet  = GlobalPointNet(channels       = global_module_cfg['global_pointnet_cfg']['channels'],
                                         kernel_size    = global_module_cfg['global_pointnet_cfg']['kernel_size'])
        self.grnn       = GlobalRNN(hidden_size             = global_module_cfg['global_rnn_cfg']['hidden_size'], 
                                    num_layers              = global_module_cfg['global_rnn_cfg']['num_layers'], 
                                    dropout                 = global_module_cfg['global_rnn_cfg']['dropout'], 
                                    fc_channels             = global_module_cfg['global_rnn_cfg']['fc_channels'], 
                                    learnable_init_state    = global_module_cfg['global_rnn_cfg']['learnable_init_state'])
    
    def call(self, x, batch_size = 1, length_size = 32, training = False):
        x               = self.gpointnet(x, training = training)
        x               = tf.reshape(x, [batch_size, length_size, self.gpointnet.channels[-1]]) # [], x.shape = (1, 32, 64)
        g_vec, g_loc    = self.grnn(x, training = training, batch_size = batch_size)
        return g_vec, g_loc

