from tensorflow.keras.preprocessing.image import ImageDataGenerator       #Helps load and prepare images for traning to provide traning to model
from tensorflow.keras.models import Sequential                            # To create your model step by step.
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout    #Layers that help the model "see" images and learn patterns.
from tensorflow.keras.optimizers import Adam   #A type of optimizer that helps the model learn better.


# Paths to your dataset
train_path ="dataset/training_set/training_set"
val_path = "dataset/test_set/test_set"

# Image data generator
train_datagen = ImageDataGenerator(rescale=1./255)   #“Hey, when you load the dog and cat images, please scale the pixel values down to between 0 and 1.”
val_datagen = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(
    train_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary'
)
                            # Just training the model isn’t enough — we need to check how well it's learning using new data it hasn't seen (this is the validation set).
                            # This helps prevent a problem called overfitting (when your model memorizes instead of learning).
val_set = val_datagen.flow_from_directory(
    val_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary'
)

# Build model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train model
model.fit(train_set, epochs=10, validation_data=val_set)

# Save model with new name
model.save("dog_vs_cat_model.h5")

print("✅ Model training complete and saved as dog_vs_cat_model.h5")
