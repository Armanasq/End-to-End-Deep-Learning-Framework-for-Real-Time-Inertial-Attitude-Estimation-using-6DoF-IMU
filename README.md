# Generalizable inertial attitude estimation using 6DoF IMUs

Research implementation accompanying:

Arman Asgharpoor Golroudbari and Mohammad Hossein Sabour. *Generalizable end-to-end deep learning frameworks for real-time attitude estimation using 6DoF inertial measurement units*. Measurement, 2023, article 113105.

[Published article](https://doi.org/10.1016/j.measurement.2023.113105) · [Preprint](https://arxiv.org/abs/2302.06037) · [Archived software](https://doi.org/10.5281/zenodo.7850047)

The study investigates learned attitude estimation across motion patterns, datasets and sampling rates using accelerometer and gyroscope measurements. The published models combine convolutional and bidirectional recurrent layers with quaternion regression. Magnetometer-related helpers and comparative filters in the source are not the inputs to the paper's 6DoF models.

![Model A architecture](Model_A.png)

## Implementation

| File | Role |
|---|---|
| [model.py](model.py) | Keras model constructors, including Model_A and alternative architectures |
| [BestModelCode.py](BestModelCode.py) | Additional model variants and ablations |
| [train_A_G_Fs.py](train_A_G_Fs.py) | Training entry point and dataset assembly |
| [dataset_loader.py](dataset_loader.py) | Dataset-specific readers, sensor fields and sampling frequencies |
| [util.py](util.py) | Window construction, quaternion operations, losses and filter comparisons |
| [learning.py](learning.py) | Learning-rate search |
| [Bench.py](Bench.py), [test.py](test.py), [PlotError.py](PlotError.py) | Historical benchmarking, evaluation and plotting scripts |
| Model_A_B500_E300_V2.hdf5 | Stored Keras model artifact; filename retained from the original release |

## Input contract

Model_A accepts acceleration and angular-rate windows of shape (batch, window_size, 3) and a sampling-frequency array of shape (batch, 1). The model concatenates convolutional features, a bidirectional LSTM representation and a frequency embedding before quaternion prediction and normalization.

The data readers and windowing helpers have dataset-specific conventions. Use their actual return order and target timestamps when constructing inputs; acceleration and angular-rate channels are not interchangeable. The original training configuration uses a 100-sample window, stride 4 and 300 epochs. A centered window and bidirectional recurrent network do not constitute a strictly causal sample-by-sample estimator. Report the window latency and computational latency separately if deploying an online variant.

## Reproduction status

```sh
git clone https://github.com/Armanasq/End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU.git
cd End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU
```

The original code uses TensorFlow/Keras, TensorFlow Addons, NumPy, numpy-quaternion, SciPy, pandas, h5py, scikit-learn, matplotlib, AHRS, numba and keras-tcn. The historical dependency versions are not pinned. The evaluation scripts also reference RIANN and keras-radam; one imports a model module that is absent from the current tree. A fresh installation and complete benchmark have not been verified.

Before running the training script:

1. Obtain the datasets described in the article under their respective terms.
2. Inspect the paths, field order and sampling conventions in dataset_loader.py. Configure the dataset root expected by that module.
3. Establish a compatible legacy TensorFlow/Keras environment and record the resolved versions.
4. Review the split and windowing logic. For new generalization studies, separate recordings or subjects before window construction to avoid overlapping-window leakage.
5. Inspect checkpoint serialization and custom layers before loading the stored model. Only deserialize trusted model artifacts.

The original training entry point is train_A_G_Fs.py. It is not presented as a verified one-command reproduction. Numerical performance should be taken from the paper until an independent rerun is recorded with its exact environment and data split.


The current tree does not contain a standalone licence file. Consult the archived release and the authors before redistributing code or model weights. Dataset licences remain separate.

## Author and maintainer

**Arman Asgharpoor Golroudbari**

[ORCID](https://orcid.org/0000-0001-6271-4533) · [Google Scholar](https://scholar.google.com/citations?user=IlAgF9UAAAAJ) · [Academic website](https://armanasq.github.io/) · [GitHub](https://github.com/Armanasq) · [Academic email](mailto:A.Asgharpoor@ut.ac.ir)

## Citation

For the published scientific contribution, cite the Measurement article. Citation metadata is provided in [CITATION.cff](CITATION.cff).

```bibtex
@article{golroudbari2023attitude,
  author = {Asgharpoor Golroudbari, Arman and Sabour, Mohammad Hossein},
  title = {{Generalizable end-to-end deep learning frameworks for real-time attitude estimation using 6DoF inertial measurement units}},
  journal = {Measurement},
  year = {2023},
  pages = {113105},
  doi = {10.1016/j.measurement.2023.113105}
}
```

For the archived software release:

```bibtex
@software{golroudbari2023attitude_software,
  author = {Asgharpoor Golroudbari, Arman and Sabour, Mohammad Hossein},
  title = {{End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU}},
  year = {2023},
  version = {1.0.0},
  doi = {10.5281/zenodo.7850047},
  url = {https://github.com/Armanasq/End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU}
}
```
