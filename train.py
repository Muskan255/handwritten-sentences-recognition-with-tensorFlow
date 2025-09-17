Train.py

import tensorflow as tf
try: 
    [tf.config.experimental.set_memory_growth(gpu, True) for gpu in tf.config.experimental.list_physical_devices("GPU")]
except: 
    pass

from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard

from mltu.preprocessors import ImageReader
from mltu.transformers import ImageResizer, LabelIndexer, LabelPadding, ImageShowCV2
from mltu.augmentors import RandomBrightness, RandomRotate, RandomErodeDilate, RandomSharpen
from mltu.annotations.images import CVImage

from mltu.tensorflow.dataProvider import DataProvider
from mltu.tensorflow.losses import CTCloss
from mltu.tensorflow.callbacks import Model2onnx, TrainLogger
from mltu.tensorflow.metrics import CERMetric, WERMetric

from model import train_model
from configs import ModelConfigs

import os
from tqdm import tqdm
import sys

def load_dataset():
    """Load and process the handwriting dataset"""
    print("Loading dataset...")
    
    sentences_txt_path = os.path.join("Datasets", "MyHandwriting", "ascii", "sentences.txt")
    sentences_folder_path = os.path.join("Datasets", "MyHandwriting", "sentences")
    
    # Check if dataset exists
    if not os.path.exists(sentences_txt_path):
        print(f"Error: Dataset file not found at {sentences_txt_path}")
        print("Please ensure you have downloaded and extracted the IAM dataset")
        sys.exit(1)
    
    if not os.path.exists(sentences_folder_path):
        print(f"Error: Dataset folder not found at {sentences_folder_path}")
        print("Please ensure you have downloaded and extracted the IAM dataset")
        sys.exit(1)

    dataset, vocab, max_len = [], set(), 0
    skipped_files = 0
    total_files = 0
    
    print("Processing dataset entries...")
    with open(sentences_txt_path, "r") as f:
        words = f.readlines()
    
    for line in tqdm(words, desc="Processing sentences"):
        if line.startswith("#"):
            continue

        line_split = line.split(" ")
        if len(line_split) < 9:  # Ensure we have enough parts
            continue
            
        if line_split[2] == "err":
            continue

        total_files += 1
        folder1 = line_split[0][:3]
        folder2 = "-".join(line_split[0].split("-")[:2])
        file_name = line_split[0] + ".png"
        label = line_split[-1].rstrip("\n")

        # Replace "|" with " " in label
        label = label.replace("|", " ")

        rel_path = os.path.join(sentences_folder_path, folder1, folder2, file_name)
        if not os.path.exists(rel_path):
            skipped_files += 1
            if skipped_files <= 10:  # Only print first 10 missing files
                print(f"File not found: {rel_path}")
            continue

        dataset.append([rel_path, label])
        vocab.update(list(label))
        max_len = max(max_len, len(label))

    print(f"\nDataset loading complete:")
    print(f"  Total entries processed: {total_files}")
    print(f"  Valid samples found: {len(dataset)}")
    print(f"  Skipped files: {skipped_files}")
    print(f"  Vocabulary size: {len(vocab)}")
    print(f"  Maximum text length: {max_len}")
    
    if len(dataset) == 0:
        print("Error: No valid samples found in dataset!")
        sys.exit(1)
    
    return dataset, vocab, max_len

def create_data_providers(dataset, configs):
    """Create training and validation data providers"""
    print("Creating data providers...")
    
    # Create a data provider for the dataset
    data_provider = DataProvider(
        dataset=dataset,
        skip_validation=True,
        batch_size=configs.batch_size,
        data_preprocessors=[ImageReader(CVImage)],
        transformers=[
            ImageResizer(configs.width, configs.height, keep_aspect_ratio=True),
            LabelIndexer(configs.vocab),
            LabelPadding(max_word_length=configs.max_text_length, padding_value=len(configs.vocab)),
        ],
    )

    # Split the dataset into training and validation sets
    train_data_provider, val_data_provider = data_provider.split(split=0.9)

    # Augment training data with random brightness, rotation and erode/dilate
    train_data_provider.augmentors = [
        RandomBrightness(delta=0.3), 
        RandomErodeDilate(kernel_size=(3, 3)),
        RandomSharpen(),
    ]
    
    print(f"Training samples: {len(train_data_provider)}")
    print(f"Validation samples: {len(val_data_provider)}")
    
    return train_data_provider, val_data_provider

def create_model(configs):
    """Create and compile the model"""
    print("Creating model architecture...")
    
    # Creating TensorFlow model architecture
    model = train_model(
        input_dim=(configs.height, configs.width, 3),
        output_dim=len(configs.vocab),
    )

    # Compile the model and print summary
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=configs.learning_rate), 
        loss=CTCloss(), 
        metrics=[
            CERMetric(vocabulary=configs.vocab),
            WERMetric(vocabulary=configs.vocab)
        ],
        run_eagerly=False
    )
    
    print("Model summary:")
    model.summary(line_length=110)
    
    return model

def setup_callbacks(configs):
    """Setup training callbacks"""
    print("Setting up callbacks...")
    
    callbacks = [
        EarlyStopping(monitor="val_CER", patience=20, verbose=1, mode="min"),
        ModelCheckpoint(
            f"{configs.model_path}/model.h5", 
            monitor="val_CER", 
            verbose=1, 
            save_best_only=True, 
            mode="min"
        ),
        TrainLogger(configs.model_path),
        TensorBoard(f"{configs.model_path}/logs", update_freq=1),
        ReduceLROnPlateau(
            monitor="val_CER", 
            factor=0.9, 
            min_delta=1e-10, 
            patience=5, 
            verbose=1, 
            mode="auto"
        ),
        Model2onnx(f"{configs.model_path}/model.h5")
    ]
    
    return callbacks

def main():
    """Main training function"""
    print("Starting handwritten sentence recognition training...")
    print("=" * 60)
    
    # Load dataset
    dataset, vocab, max_len = load_dataset()
    
    # Create a ModelConfigs object to store model configurations
    configs = ModelConfigs()

    # Save vocab and maximum text length to configs
    configs.vocab = "".join(sorted(vocab))
    configs.max_text_length = max_len
    configs.validate_dataset_params()
    configs.save()
    
    print(f"Configuration saved to: {configs.model_path}")

    # Create data providers
    train_data_provider, val_data_provider = create_data_providers(dataset, configs)
    
    # Create model
    model = create_model(configs)
    
    # Setup callbacks
    callbacks = setup_callbacks(configs)
    
    # Train the model
    print("Starting training...")
    print("=" * 60)
    
    history = model.fit(
        train_data_provider,
        validation_data=val_data_provider,
        epochs=configs.train_epochs,
        callbacks=callbacks,
        workers=configs.train_workers
    )

    # Save training and validation datasets as csv files
    print("Saving dataset splits...")
    train_data_provider.to_csv(os.path.join(configs.model_path, "train.csv"))
    val_data_provider.to_csv(os.path.join(configs.model_path, "val.csv"))
    
    print("Training completed!")
    print(f"Model saved to: {configs.model_path}")
    
    return history, configs

if _name_ == "_main_":
    try:
        history, configs = main()
        print("\n🎉 Training completed successfully!")
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()