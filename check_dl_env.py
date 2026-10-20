import sys
print("Python:", sys.version)

try:
    import torch
    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))
        print("Device Count:", torch.cuda.device_count())
except ImportError:
    print("PyTorch is NOT installed in .venv")
except Exception as e:
    print("PyTorch error:", e)

try:
    import tensorflow as tf
    print("TensorFlow Version:", tf.__version__)
    print("GPU Devices:", tf.config.list_physical_devices('GPU'))
except ImportError:
    print("TensorFlow is NOT installed in .venv")
except Exception as e:
    print("TensorFlow error:", e)
