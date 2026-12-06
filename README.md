# Waste Classification Using Convolutional Neural Network (CNN)

Deep Learning Mini Project (Ex.No 9) - Mini Project on Real World Applications

## Problem Statement
Waste classification is important for proper waste management and recycling. Manual
classification is time-consuming and error-prone. This project builds a Deep Learning
system that automatically classifies waste images into six categories:
**cardboard, glass, metal, paper, plastic, and trash.**

## Objectives
- Study image classification using Deep Learning and understand how a CNN works
- Train a model using waste images and classify new images automatically
- Display the predicted category and confidence
- Evaluate the model using training and validation accuracy

## Proposed Solution
A CNN with **MobileNetV2 transfer learning**. Images are resized to 224 x 224, augmented
(flip, rotation, zoom), and passed through a pretrained MobileNetV2 base followed by
custom classification layers.

## Methodology
1. Collect the waste image dataset
2. Split into training (80%) and validation (20%) data
3. Resize images to 224 x 224
4. Apply augmentation (flipping, rotation, zooming)
5. Load pretrained MobileNetV2
6. Add classification layers (GlobalAveragePooling, Dense 128, Dropout 0.3, Softmax)
7. Train, then fine-tune the last 20 layers
8. Input a new waste image
9. Predict the waste category and confidence
10. Display the result and accuracy graphs

## Tech Stack
Python | TensorFlow / Keras | MobileNetV2 | NumPy | Matplotlib

## Dataset
Garbage Classification Dataset - 2527 images, 6 classes. Place the class folders inside
the `dataset/` folder (see `dataset/README.md`).

## How to Run
```bash
pip install -r requirements.txt
python waste_classification.py
# or predict a specific image:
python waste_classification.py path/to/image.jpg
```

## Results
| Metric | Value |
|---|---|
| Final Training Accuracy | 89.52 % |
| Final Validation Accuracy | 88.71 % |

Sample prediction: **metal** with **96.65 %** confidence.

![Sample prediction](screenshots/output.png)

## Advantages
- Automatically classifies different waste types and reduces manual sorting
- Provides prediction with confidence
- Useful for smart waste management

## Future Scope
- Add more waste categories and use larger datasets
- Detect multiple waste objects in one image
- Real-time camera-based system
- Integration with smart waste bins

## Author
Janani D
