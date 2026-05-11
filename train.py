import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    # Image size expected by MobileNetV2
    img_size = (224, 224)
    batch_size = 32
    epochs = 20

    # Data augmentation and loading
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2, # 20% for validation
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        rotation_range=20
    )

    print("Loading training data...")
    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    print("Loading validation data...")
    val_generator = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    if train_generator.num_classes < 2:
        print(f"Error: Expected at least 2 classes, but found {train_generator.num_classes}.")
        print("Please run collect_data.py to collect both plastic and paper images.")
        return
    
    # Save class indices for inference
    class_indices_path = os.path.join(base_dir, 'class_indices.json')
    with open(class_indices_path, 'w') as f:
        json.dump(train_generator.class_indices, f)
    print(f"Class indices saved to {class_indices_path}")

    print("Building MobileNetV2 model...")
    # Base model MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze the base model

    # Custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(train_generator.num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    print("--- Starting Training ---")
    
    # Callback to save best model based on validation accuracy
    model_path = os.path.join(base_dir, 'model.h5')
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    try:
        model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=[checkpoint]
        )
        print(f"Training complete. Best model saved as {model_path}")
    except Exception as e:
        print(f"Training failed. Error: {e}")

if __name__ == "__main__":
    main()
