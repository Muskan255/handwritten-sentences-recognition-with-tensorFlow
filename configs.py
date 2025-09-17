import os
from datetime import datetime

from mltu.configs import BaseModelConfigs

class ModelConfigs(BaseModelConfigs):
    def __init__(self):
        super().__init__()
        # Create directories if they don't exist
        self.model_path = os.path.join("Models/04_sentence_recognition", datetime.strftime(datetime.now(), "%Y%m%d%H%M"))
        os.makedirs(self.model_path, exist_ok=True)
        
        # Validate parameters
        self.height = 96
        self.width = 1408
        if self.height <= 0 or self.width <= 0:
            raise ValueError("Invalid image dimensions")
            
        self.batch_size = 32
        self.learning_rate = 0.0005
        self.train_epochs = 1000
        self.train_workers = 20
        
        # Initialize empty values
        self.vocab = ""
        self.max_text_length = 0