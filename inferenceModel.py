inferenceModel.py

import cv2
import typing
import numpy as np
import os
import sys
from pathlib import Path

from mltu.inferenceModel import OnnxInferenceModel
from mltu.utils.text_utils import ctc_decoder, get_cer, get_wer
from mltu.transformers import ImageResizer

class ImageToWordModel(OnnxInferenceModel):
    """ONNX-based inference model for handwritten sentence recognition"""
    
    def _init_(self, char_list: typing.Union[str, list], *args, **kwargs):
        super()._init_(*args, **kwargs)
        self.char_list = char_list

    def predict(self, image: np.ndarray):
        """
        Predict text from handwritten sentence image
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Predicted text string
        """
        # Resize image maintaining aspect ratio
        image = ImageResizer.resize_maintaining_aspect_ratio(image, *self.input_shapes[0][1:3][::-1])

        # Prepare image for model input
        image_pred = np.expand_dims(image, axis=0).astype(np.float32)

        # Run inference
        preds = self.model.run(self.output_names, {self.input_names[0]: image_pred})[0]

        # Decode CTC output
        text = ctc_decoder(preds, self.char_list)[0]

        return text


class TensorFlowInferenceModel:
    """TensorFlow-based inference model for handwritten sentence recognition"""
    
    def _init_(self, model_path: str, configs_path: str = None):
        """
        Initialize the TensorFlow inference model
        
        Args:
            model_path: Path to saved model (.h5 file)
            configs_path: Path to config file (optional)
        """
        from mltu.configs import BaseModelConfigs
        from model import train_model
        
        # Load configurations
        if configs_path:
            self.configs = BaseModelConfigs.load(configs_path)
        else:
            # Try to find configs in the same directory as model
            model_dir = os.path.dirname(model_path)
            config_file = os.path.join(model_dir, "configs.yaml")
            if os.path.exists(config_file):
                self.configs = BaseModelConfigs.load(config_file)
            else:
                raise ValueError(f"Config file not found. Please provide configs_path or ensure configs.yaml is in {model_dir}")
        
        # Create model architecture
        self.model = train_model(
            input_dim=(self.configs.height, self.configs.width, 3),
            output_dim=len(self.configs.vocab)
        )
        
        # Load weights
        self.model.load_weights(model_path)
        self.char_list = self.configs.vocab
        
    def predict(self, image: np.ndarray):
        """
        Predict text from handwritten sentence image
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Predicted text string
        """
        # Resize image maintaining aspect ratio
        image = ImageResizer.resize_maintaining_aspect_ratio(
            image, 
            self.configs.width, 
            self.configs.height
        )
        
        # Normalize and prepare for model
        image = image.astype(np.float32) / 255.0
        image_pred = np.expand_dims(image, axis=0)
        
        # Run inference
        preds = self.model.predict(image_pred, verbose=0)
        
        # Decode CTC output
        text = ctc_decoder(preds, self.char_list)[0]
        
        return text


def test_model_on_validation_set(model_path: str, configs_path: str = None, max_samples: int = 100):
    """
    Test the model on validation dataset
    
    Args:
        model_path: Path to trained model
        configs_path: Path to config file
        max_samples: Maximum number of samples to test
    """
    import pandas as pd
    from tqdm import tqdm
    
    # Load model
    if model_path.endswith('.onnx'):
        from mltu.configs import BaseModelConfigs
        configs = BaseModelConfigs.load(configs_path)
        model = ImageToWordModel(model_path=model_path, char_list=configs.vocab)
    else:
        model = TensorFlowInferenceModel(model_path, configs_path)
    
    # Find validation CSV
    model_dir = os.path.dirname(model_path)
    val_csv_path = os.path.join(model_dir, "val.csv")
    
    if not os.path.exists(val_csv_path):
        print(f"Validation CSV not found at {val_csv_path}")
        return
    
    # Load validation data
    df = pd.read_csv(val_csv_path)
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    
    accum_cer, accum_wer = [], []
    correct_predictions = 0
    
    print(f"Testing model on {len(df)} validation samples...")
    
    for idx, (image_path, label) in tqdm(enumerate(df.values), total=len(df)):
        try:
            # Handle path separators
            image_path = image_path.replace("\\", "/")
            
            if not os.path.exists(image_path):
                print(f"Warning: Image not found: {image_path}")
                continue
                
            # Load and predict
            image = cv2.imread(image_path)
            if image is None:
                print(f"Warning: Could not load image: {image_path}")
                continue
                
            prediction_text = model.predict(image)
            
            # Calculate metrics
            cer = get_cer(prediction_text, label)
            wer = get_wer(prediction_text, label)
            
            accum_cer.append(cer)
            accum_wer.append(wer)
            
            if prediction_text.lower().strip() == label.lower().strip():
                correct_predictions += 1
            
            # Print sample results
            if idx < 10:  # Show first 10 predictions
                print(f"\nSample {idx + 1}:")
                print(f"  Image: {os.path.basename(image_path)}")
                print(f"  Label: '{label}'")
                print(f"  Prediction: '{prediction_text}'")
                print(f"  CER: {cer:.3f}, WER: {wer:.3f}")
                
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    # Calculate final metrics
    if accum_cer:
        avg_cer = np.mean(accum_cer)
        avg_wer = np.mean(accum_wer)
        accuracy = correct_predictions / len(accum_cer)
        
        print(f"\n{'='*50}")
        print(f"VALIDATION RESULTS")
        print(f"{'='*50}")
        print(f"Samples tested: {len(accum_cer)}")
        print(f"Average CER: {avg_cer:.3f}")
        print(f"Average WER: {avg_wer:.3f}")
        print(f"Exact match accuracy: {accuracy:.3f} ({correct_predictions}/{len(accum_cer)})")
        print(f"{'='*50}")
    else:
        print("No valid samples processed!")


def predict_single_image(model_path: str, image_path: str, configs_path: str = None, show_image: bool = True):
    """
    Predict text from a single image
    
    Args:
        model_path: Path to trained model
        image_path: Path to input image
        configs_path: Path to config file
        show_image: Whether to display the image
    """
    # Load model
    if model_path.endswith('.onnx'):
        from mltu.configs import BaseModelConfigs
        configs = BaseModelConfigs.load(configs_path)
        model = ImageToWordModel(model_path=model_path, char_list=configs.vocab)
    else:
        model = TensorFlowInferenceModel(model_path, configs_path)
    
    # Load and predict
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load image: {image_path}")
        return
    
    prediction = model.predict(image)
    
    print(f"Image: {image_path}")
    print(f"Prediction: '{prediction}'")
    
    if show_image:
        cv2.imshow("Input Image", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return prediction


if _name_ == "_main_":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python inferenceModel.py <model_path> [operation] [additional_args]")
        print("\nOperations:")
        print("  test - Test on validation set")
        print("  predict <image_path> - Predict single image")
        print("\nExamples:")
        print("  python inferenceModel.py Models/04_sentence_recognition/202301131202/model.h5 test")
        print("  python inferenceModel.py Models/04_sentence_recognition/202301131202/model.onnx predict image.png")
        sys.exit(1)
    
    model_path = sys.argv[1]
    operation = sys.argv[2] if len(sys.argv) > 2 else "test"
    
    # Determine config path
    model_dir = os.path.dirname(model_path)
    configs_path = os.path.join(model_dir, "configs.yaml")
    
    if not os.path.exists(configs_path):
        print(f"Config file not found: {configs_path}")
        sys.exit(1)
    
    try:
        if operation == "test":
            max_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 100
            test_model_on_validation_set(model_path, configs_path, max_samples)
        elif operation == "predict":
            if len(sys.argv) < 4:
                print("Please provide image path for prediction")
                sys.exit(1)
            image_path = sys.argv[3]
            predict_single_image(model_path, image_path, configs_path)
        else:
            print(f"Unknown operation: {operation}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()