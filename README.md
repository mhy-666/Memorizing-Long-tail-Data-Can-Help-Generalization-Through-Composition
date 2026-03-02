
# Memorizing Long-tail Data Can Help Generalization Through Composition

Official code for "Memorizing Long-tail Data Can Help Generalization Through Composition
" (ICLR 2026)

## Model Definitions

* **`resnet_mnist_models_regression.py`**
  Defines and implements all ResNet model variants.

---

## Performance Evaluation

* **`compute_infl_gaussian_mixtures.ipynb`**
  Generates test performance plots for experiments on the Gaussian Mixtures dataset.

* **`compute_infl_mnist_combinatorial_3_channels.ipynb`**
  Generates test performance plots for all MNIST-related experiments, including those with the new target function.

* **`get_model_pred_gaussian_mixtures.py`**
  Computes test loss using OOD (out-of-distribution) test data from the Gaussian Mixtures experiments.

* **`get_model_pred_mnist_combinatorial_3_channels.py`**
  Computes test loss using OOD test data from MNIST-related experiments.

* **`get_test_performance_omniglot_testdata.ipynb`**
  Computes test loss using OOD test data from MNIST+Omniglot experiments.

---

## Dataset Generation

* **`generate_dataset_gaussian_mixtures.ipynb`**
  Generates the dataset and OOD test data for the Gaussian Mixtures experiments. Includes sample training code.

* **`generate_dataset_mnist_combinatorial_3_channels.ipynb`**
  Generates datasets for all MNIST-related experiments. Code for the new target function is provided in annotated sections—replace the corresponding comments to enable it. Includes sample training code.

* **`generate_subset_indices.ipynb`**
  Generates training subset indices for both MNIST and Gaussian Mixtures experiments. Code for Gaussian Mixtures is included in commented sections—replace the comments to activate it.

* **`generate_test_data_mnist_combinatorial_3_channels_omniglot.ipynb`**
  Generates OOD test data for MNIST+Omniglot experiments.

* **`generate_test_data_mnist_combinatorial_3_channels.ipynb`**
  Generates OOD test data for MNIST experiments.

---

## Theoretical Setting

* **`theoretical_setting.ipynb`**
  Generates datasets defined in the theoretical setting and computes in- and out-of-distribution test loss for a linear model. Also calculates the average error of β on common and long-tail features.

* **`theoretical_setting_plot.ipynb`**
  Produces plots for in- and out-of-distribution test loss and the average error of β on both common and long-tail features.

---

## Model Training

* **`train_combinatorial_gaussian_mixtures.py`**
  Training script for models used in the Gaussian Mixtures experiments.

* **`train_combinatorial_mnist_3_channels.py`**
  Training script for models used in MNIST-related experiments, including MNIST+Omniglot.

---
