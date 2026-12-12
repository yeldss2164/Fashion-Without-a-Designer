
# Model Card — Fashion Style Classifier

## Model
PCA (30 components) + Logistic Regression.

## Dataset
Fashion-MNIST, 12000 training images and 10000 test images.

## Intended Use
Clothing classification and style recommendations.

## Performance
Original accuracy: 0.8086
Mitigated accuracy: 0.7938

## Fairness
TPR Gap before: 0.1954
TPR Gap after: 0.0697

FPR Gap before: 0.0205
FPR Gap after: 0.0205

## Mitigation
Reweighting by clothing category and image brightness.
Selected strength: 1.0

## Limitations
Low-resolution grayscale images.
Brightness is an approximate visual style feature.
The model was evaluated only on Fashion-MNIST.

## Author
Yeldos Taipaqov, IT2-2310
