model.py

from keras import layers
from keras.models import Model

from mltu.tensorflow.model_utils import residual_block


def train_model(input_dim, output_dim, activation="leaky_relu", dropout=0.2):
    """
    Creates a CNN+RNN model for handwritten sentence recognition.
    
    Architecture:
    1. CNN backbone with residual blocks for feature extraction
    2. Reshape for sequence modeling
    3. Bidirectional LSTM layers for sequence-to-sequence learning
    4. Dense layer with softmax for character prediction at each time step
    
    Args:
        input_dim: Tuple of (height, width, channels) for input images
        output_dim: Size of vocabulary (number of characters)
        activation: Activation function to use
        dropout: Dropout rate for regularization
    
    Returns:
        Keras Model ready for CTC training
    """
    
    inputs = layers.Input(shape=input_dim, name="input")

    # Normalize images here instead of in preprocessing step
    input = layers.Lambda(lambda x: x / 255)(inputs)

    # CNN backbone with residual blocks
    # First block - establish initial features
    x1 = residual_block(input, 32, activation=activation, skip_conv=True, strides=1, dropout=dropout)

    # Downsample while increasing channels
    x2 = residual_block(x1, 32, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x3 = residual_block(x2, 32, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    # Further feature extraction
    x4 = residual_block(x3, 64, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x5 = residual_block(x4, 64, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    # Deep feature extraction
    x6 = residual_block(x5, 128, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x7 = residual_block(x6, 128, activation=activation, skip_conv=True, strides=1, dropout=dropout)

    # Final feature extraction
    x8 = residual_block(x7, 128, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x9 = residual_block(x8, 128, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    # Reshape for sequence modeling
    # Combine height and width dimensions into sequence length
    squeezed = layers.Reshape((x9.shape[-3] * x9.shape[-2], x9.shape[-1]))(x9)

    # Bidirectional LSTM for sequence-to-sequence learning
    # First LSTM layer with more units
    blstm = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(squeezed)
    blstm = layers.Dropout(dropout)(blstm)

    # Second LSTM layer with fewer units
    blstm = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(blstm)
    blstm = layers.Dropout(dropout)(blstm)

    # Output layer with +1 for CTC blank token
    output = layers.Dense(output_dim + 1, activation="softmax", name="output")(blstm)

    model = Model(inputs=inputs, outputs=output)
    return model


def create_inference_model(model_path, input_dim, vocab_size):
    """
    Creates a model for inference from saved weights.
    
    Args:
        model_path: Path to saved model weights
        input_dim: Input dimensions for the model
        vocab_size: Size of the vocabulary used during training
    
    Returns:
        Loaded model ready for inference
    """
    # Reconstruct the model architecture
    model = train_model(input_dim, vocab_size)
    
    # Load the trained weights
    model.load_weights(model_path)
    
    return model


def get_model_summary(input_dim=(96, 1408, 3), vocab_size=95):
    """
    Create a model and return its summary for inspection.
    
    Args:
        input_dim: Input dimensions
        vocab_size: Vocabulary size
    
    Returns:
        Model summary string
    """
    model = train_model(input_dim, vocab_size)
    return model.summary()


if _name_ == "_main_":
    # Test model creation
    print("Testing model creation...")
    
    # Standard dimensions for handwritten sentences
    input_shape = (96, 1408, 3)
    vocab_size = 95  # Typical for alphanumeric + punctuation
    
    try:
        model = train_model(input_shape, vocab_size)
        print(f"✓ Model created successfully!")
        print(f"✓ Input shape: {model.input_shape}")
        print(f"✓ Output shape: {model.output_shape}")
        print(f"✓ Total parameters: {model.count_params():,}")
        
        # Print summary
        model.summary(line_length=100)
        
    except Exception as e:
        print(f"✗ Error creating model: {e}")
        import traceback
        traceback.print_exc()