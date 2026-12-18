# Audio event detection STM32 model training

This tutorial shows how to train from scratch or apply transfer learning on an AED model.
As an example we will demonstrate the workflow on the [ESC-10]("https://github.com/karolpiczak/ESC-50") classification dataset.

`Note:` If you are training a model in order to deploy it with the [STM32 application code](../../application_code/sensing/STM32U5/README.md), please check out the application specifications [here](./README_DEPLOYMENT.md).

## <a id="">Table of contents</a>

<details open><summary><a href="#1"><b>1. Download the dataset and extract it</b></a></summary><a id="1"></a>

ESC-10 is distributed as part of a larger dataset, ESC-50. In this tutorial, we will download the ESC-50 dataset, but only use the ESC-10 subset for training, evaluating or performing transfer learning on the models.

Download the latest dataset release from https://github.com/karolpiczak/ESC-50#download .

Then, extract the archive to a folder of your choice. 

By default, the audio event detection use case expects that datasets are given in ESC format, meaning the same format as the [ESC-50](https://github.com/karolpiczak/ESC-50) dataset.

This means that your dataset must be comprised of 
- A folder containing the audio files. All audio files must share the same format. No mixing .wav and .flac in the same folder, for example.
- A .csv file with at least a "filename" column and a "category" column.
  - The "filename" column must contain the filenames of the audio files (with or without the file extension).
  - The "category" column must contain the label(s) in string format. For multi-label datasets, this column should contain lists of strings.
  
For example, such a .csv file (with a single row here) would look like this : 

| `filename` | `category` |
|:---------------------------|:-----------|
| '1-137-A-32.wav'     | 'dog' |


The model zoo also supports specific dataset that are not provided in ESC format, such as FSD50K. 
These datasets are usually not provided in the ESC format expected by the model zoo.
Fortunately, for such datasets, scripts converting these datasets to the ESC format used by the model zoo are provided, so you don't need to do any of the work yourself.

If you want to use FSD50K, download the latest release from https://zenodo.org/record/4060432 .
Then, extract the several archives you have downloaded to a folder of your choice.

For more details on how to use FSD50K in the model zoo, please consult section 8 of the [main README](./README_OVERVIEW.md).

</details>
<details open><summary><a href="#2"><b>2. Create your configuration file</b></a></summary><a id="2"></a>
<ul><details open><summary><a href="#2-1">2.1 Overview</a></summary><a id="2-1"></a>

The training, evaluation, quantization and benchmarking of the model are driven by a configuration file written in the YAML language. This configuration file is called [user_config.yaml](../user_config.yaml) and is located in the [tf/src](../tf/src) directory.

A configuration file includes the following sections:

- `general`, describes your project, including project name, directory where to save models, etc.
- `model`, parameters specific to the model you want to use
- `operation_mode`, a string describing the operation mode of the model zoo. You'll want to set it to "training" for this tutorial.
- `dataset`, describes the dataset your are using, including directory paths, class names, etc.
- `dataset_specific`, parameters specific to certain datasets supported by the model zoo(currently, only FSD50K)
- `preprocessing`, parameters used to perform time-domain processing on the audio data
- `feature_extraction`, parameters used to perform frequency-domain processing of the audio-data, e.g. spectrogram computation.
- `training`, specifies your training setup, including batch size, number of epochs, optimizer, callbacks, etc.
- `quantization`, specifies the quantization configuration to reduce your model memory usage and inference time.
- `stm32ai`, specifies the STEdgeAI Core configuration to benchmark your model on a board, including memory footprints, inference time, etc.
- `mlflow`, specifies the folder to save MLFlow logs.
- `hydra`, specifies the folder to save Hydra logs.

This tutorial only describes enough settings for you to be able to run the training service. Please refer  to the [main README](./README_OVERVIEW.md) for more information. The model zoo offers many more features than those described in this short tutorial.

<ul><details open><summary><a href="#2-1-1">2.1.1 Tensorflow deterministic operations</a></summary><a id="2-1-1"></a>

If you want your experiments to be fully reproducible, you need to activate the `deterministic_ops` attribute.

```yaml
general:
   deterministic_ops: True
```

Enabling the `deterministic_ops` attribute will restrict TensorFlow to use only deterministic operations on the device, but it may lead to a drop in training performance. It should be noted that not all operations in the used version of TensorFlow can be computed deterministically. If your case involves any such operation, a warning message will be displayed and the attribute will be ignored.

</details></ul>
<ul><details open><summary><a href="#2-2">2.2. Using an available configuration file</a></summary><a id="2-2"></a>

The [pretrained_models on GH](https://github.com/STMicroelectronics/stm32ai-modelzoo/audio_event_detection/) directory contains several subfolders, one for each model architecture.
Some of these models need quite different pre-processing, feature extraction and training parameters, and using different ones could lead to wildly varying performance.

**Each of these subdirectories contains the config.yaml file that was used to train the model**.
To use these in training, copy them over to the [UC](../) folder, and rename them to `user_config.yaml`

If using one of these configuration files, you will need to change the `operation_mode` parameter to `training`. See the next section for more information

**If you want to reproduce the listed performance, we recommend you use these available .yaml files**

**Performance may be quite different if you use different parameters**

</details></ul>
<ul><details open><summary><a href="#2-3">2.3 Operation mode</a></summary><a id="2-3"></a>

The `operation_mode` attribute of the configuration file lets you choose which service of the model zoo you want to use (training, evaluation, quantization, deployment, or benchmarking). You can even chain these services together ! Refer to section 3.2 of the [main README](./README_OVERVIEW.md)

For this tutorial, you just need to set `operation_mode` to `"training"`, like so : 

```yaml
operation_mode: training
```

</details></ul>
<ul><details open><summary><a href="#2-4">2.4 General settings</a></summary><a id="2-4"></a>

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
   project_name: myproject           # Project name. Optional, defaults to "<unnamed>".
   logs_dir: logs                    # Name of the directory where log files are saved. Optional, defaults to "logs".
   saved_models_dir: saved_models    # Name of the directory where model files are saved. Optional, defaults to "saved_models".
   global_seed: 120                  # Seed used to seed random generators (an integer). Optional, defaults to 120.
   deterministic_ops: False          # Enable/disable deterministic operations (a boolean). Optional, defaults to False.
   display_figures: True             # Enable/disable the display of figures (training learning curves and confusion matrices).
                                     # Optional, defaults to True.
   gpu_memory_limit: 5              # Maximum amount of GPU memory in GBytes that TensorFlow may use (an integer).
```

The `logs_dir` attribute is the name of the directory where the MLFlow and TensorBoard files are saved. The `saved_models_dir` attribute is the name of the directory where models are saved, which includes the trained models. These two directories are located under the top level <hydra> directory.

For more details on the structure of the output directory, please consult section 1.2 of the [main README](./README_OVERVIEW.md)

</details></ul>
<ul><details open><summary><a href="#2-5">2.5 Dataset specification</a></summary><a id="2-5"></a>

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: esc10 # Name of the dataset. Use 'esc10' for ESC-10, 'fsd50k' for FSD50K and 'custom' for any other dataset
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves'] # Names of the classes to use when training your model
  file_extension: '.wav' # File extension of the audio files
  training_audio_path: ../datasets/ESC-50/audio # Mandatory
  training_csv_path:   ../datasets/ESC-50/meta/esc50.csv # Mandatory

  validation_audio_path: # Optional
  validation_csv_path: # Optional
  validation_split: 0.2  # Optional, default value is 0.2

  quantization_audio_path: # Optional
  quantization_csv_path: # Optional
  quantization_split: 0.1 # Optional

  test_audio_path: # Optional
  test_csv_path: # Optional

  multi_label: False # Set to True if dataset is multi-label
  use_garbage_class: False # See the "Handling out of distribution data" section
  n_samples_per_garbage_class: 2 # See the "Handling out of distribution data" section
  expand_last_dim: True # Set to True to make patches of shape (n_mels, n_frames, 1) instead of (n_mels, n_frames)
  seed: 120 # Optional, there is a default seed
  to_cache: True # Cache the resulting Tensorflow datasets
  shuffle: True # Shuffle the resulting Tensorflow datasets. Won't shuffle validation & test sets.
```

ESC-10 is comprised of a .csv file containing filenames and labels, and a folder containing all the audio files. You must provide a path to the .csv file and the audio directory in the configuration file, like in the example above.

In this example, no validation set path is provided, so the available data under the *training_audio_path* directory is split in two to create a training set and a validation set. By default, 80% of the data is used for the training set and the remaining 20% is used for the validation set. 

No test set path is provided in this example to evaluate the model accuracy after training Therefore, the validation set is used as the test set.

For more details on this section, please consult section 3.5 and section 6 of the [main README](./README_OVERVIEW.md)

</details></ul>
<ul><details open><summary><a href="#2-6">2.6 Loading a model</a></summary><a id="2-6"></a>

Information about the model you want to train is provided in the `model` section of the configuration file.

The YAML code below shows how you can use a Yamnet-256 model from the Model Zoo.

```yaml
model: 
  model_name: yamnet_e256 # Name of the model
  input_shape: (64, 96, 1)
  pretrained_weights: True # Set to True if you want to use pretrained weights provided in the model zoo
                            # Yamnet-256 can only be used with pretrained weights.
```

The `pretrained_weights` attribute is set to "True", which indicates that you want to load a pretrained backbone and perform transfer learning. Note that in our case, Yamnet-256 can only be used with pretrained weights, but this is not the case for other models.

For more information on the different modes of transfer learning (transfer learning, fine-tuning, training from scratch...), please consult section 5 of the [main README](./README_OVERVIEW.md).

For more information on the different models available of the model zoo, please consult appendix A of the [main README](./README_OVERVIEW.md)

You may want to use your own model instead of a model from the Model Zoo. This can be done by instead passing a path to your .h5 or .keras file to the `model_path` attribute in the `model` section, like so : 
```yaml
  model:
    model_path: <path_to_your_model.keras>
    input_shape: (64, 96, 1)
   ```

</details></ul>
<ul><details open><summary><a href="#2-7">2.7 Audio temporal domain preprocessing</a></summary><a id="2-7"></a>

When performing AED, it is customary to perform some preprocessing directly on the input waveform in the temporal domain before doing any feature extraction in the frequency domain, such as converting the waveform into a spectrogram.

In our case, we keep it simple, by resampling the input waveform to a target sample rate, clipping it between a minimum and maximum duration, removing silence, and repeating the waveform if it is shorter than the specified minimum duration.

The 'preprocessing' section handles this part of the pipeline, and an example is show below.

```yaml
preprocessing:
  min_length: 1
  max_length : 10
  target_rate: 16000 # Must be either 16000 or 48000 if deploying on a STM32 board
  top_db: 60
  frame_length: 3200
  hop_length: 3200
  trim_last_second: False
  lengthen : 'after'
```

For more details on what each parameter does, please refer to section 3.7 of the [main README](./README_OVERVIEW.md)

Different models are trained using different set of preprocessing parameters, and using different ones may lead to poor performance. Please refer to section <a href="#2.2"> 2.2 </a> of this README for instructions on how to retrieve the configuration files used to train the different pretrained models provided in the zoo.

</details></ul>
<ul><details open><summary><a href="#2-8">2.8 Audio feature extraction (frequency domain preprocessing)</a></summary><a id="2-8"></a>

In a typical AED pipeline, once the temporal domain preprocessing has been performed on the input waveform, it is usually converted to a frequency-domain representation, such as a mel-spectrogram, or array of MFCC coefficients, and the model is trained on this representation.

In the model zoo, we convert the input waveform to a log-mel spectrogram. This spectrogram is then cut into several patches of fixed size, and each patch is fed as input to the model. When running the model on the board, patches are computed on the fly, and passed as input to the model in realtime.

The 'feature_extraction' section handles this part of the pipeline, and an example is show below.

```yaml
feature_extraction:
  patch_length: 96
  n_mels: 64
  overlap: 0.25
  n_fft: 512 # Must be a power of 2 if deploying on a STM32 board
  hop_length: 160
  window_length: 400
  window: hann
  center: False
  pad_mode: constant
  power: 1.0
  fmin: 125
  fmax: 7500
  norm: None
  htk : True
  to_db : False
  include_last_patch: False
```
For more details on what each parameter does, please refer to section 3.8 of the [main README](./README_OVERVIEW.md)
Different models are trained using different set of feature extraction parameters, and using different ones may lead to poor performance. Please refer to section <a href="#2.2"> 2.2 </a> of this README for instructions on how to retrieve the configuration files used to train the different pretrained models provided in the zoo.

</details></ul>
<ul><details open><summary><a href="#2-9">2.9 Data augmentation</a></summary><a id="2-9"></a>

Data augmentation has proved an effective technique to reduce the overfit of a network and make it generalize better. It is generally useful when the dataset is small.

If you want your model's performance to transfer well to real world, real-time inference, it is important to apply data augmentation during training, in order to make your model robust to various perturbations. 
This may degrade the performance displayed when evaluating the model on its validation or test set, however the model's performance when running on the board is very often improved.

The data augmentation provided in the model zoo is applied directly on the input patches (as opposed to on the waveform), because it would be too expensive to recompute the patches each epoch.

The data augmentation currently available in the model zoo is rudimentary, but more will be coming in future updates.

The data augmentation layers applied to input patches training are specified in the optional `data_augmentation` section of the configuration file. They are only applied during training.

An example of a data augmentation section is shown below.

```yaml
data_augmentation:
  GaussianNoise: 
    enable: True
    scale : 0.1
  VolumeAugment:
    enable: True
    min_scale: 0.8
    max_scale: 1.2
  SpecAug: 
    enable : False
    freq_mask_param: 1
    time_mask_param: 1
    n_freq_mask: 3
    n_time_mask: 4
    mask_value : 0
```

For more details on what each parameter does, please refer to section 3.9 of the [main README](./README_OVERVIEW.md)

It is worth noting that the scale of Gaussian noise applied should depend on the range of values in your log melspectrogram. This is especially dependent on whether you are using spectrogram in dBfs scale or not, and the type of normalization used.

Using SpecAug can sometimes lead to drastic drops in performance. If unsure, we recommend leaving it disabled.

### TensorFlow batch mixup

Add the optional `Mixup` section alongside the existing augmentation options:

```yaml
data_augmentation:
  Mixup:
    enable: true
    alpha: 0.2
    lambda: null
    warmup_epochs: 5
```

Omitting `Mixup`, or setting `enable: false`, disables it. Other augmentation
sections can be omitted. This option is supported in the TensorFlow flow only.
It requires single-label classification with categorical targets, not multilabel
classification. Sample weights and `class_weight` are not supported with mixup.

Following [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412),
each active training batch is paired with a random permutation of itself. One
scalar `lambda ~ Beta(alpha, alpha)` is drawn per batch, and both feature tensors
and one-hot targets are interpolated using that coefficient. Same-class pairs
and self-pairs are allowed. `alpha: 0.2` controls the distribution; it does not
mean a fixed 80/20 mixture or that only 20% of examples are mixed. A numeric
`lambda` overrides sampling with a fixed coefficient in `[0, 1]`, useful for
debugging but different from the original random sampling method.

The original paper's speech experiments mix spectrogram inputs after a five-epoch
warmup. Here mixup operates on the feature batches already produced by the selected
frontend (including log-mel inputs for BC-ResNet). Processing order is existing
waveform augmentation, feature extraction, batching, mixup, existing in-model
GaussianNoise/VolumeAugment/SpecAug, then the classifier. There is no waveform
reconstruction or frontend change. Every batch is mixed after warmup; there is no
separate application probability. The final partial batch is supported.

`warmup_epochs: 5` disables mixing for epochs 1–5 and enables it from epoch 6.
This schedule is independent of learning-rate warmup and uses the epoch index
passed by `fit`. Each new trainer run starts its own warmup, including separate
curriculum-stage runs. Set `warmup_epochs: 0` for later stages when desired.
Current YAML mixup settings take precedence when restarting from an augmented
checkpoint, including when enabling mixup on an older checkpoint or disabling it.
The existing trainer's optimizer/recompile behavior is unchanged; this does not
introduce exact optimizer/RNG/epoch continuation.

The loss remains categorical cross-entropy against the mixed targets. Training
`accuracy` reports expected top-1 correctness: `lambda * correct_a +
(1 - lambda) * correct_b`. The merged rejection metric similarly credits either
rejection target when the predicted class is silence/unknown. Prediction
probabilities are never summed before choosing the predicted class. On one-hot
validation targets these metrics are ordinary accuracy and the existing merged
rejection accuracy. Training mixup accuracy is not directly comparable to clean
training accuracy.

Mixing is performed exclusively in `train_step`; validation, extra validation,
prediction and quantization calibration data are never mixed. The feature-only
forward pass remains standard. Augmented `.keras` checkpoints use registered
`MixupSequential`/`MixupAccuracy` classes; import
`audio_event_detection.tf.src.data_augmentation` before loading one with
`compile=False` in a standalone inference script. For compiled training reloads
with the merged metric, also import `MergedRejectionAccuracy` from
`audio_event_detection.tf.src.training.merged_accuracy`. Normal ST entry points
register these automatically. Exported
`best_model.keras` and quantized models contain the inference classifier only,
with no mixup operation or warmup flag. `general.global_seed` controls TensorFlow
mixup randomness; deterministic ops can be enabled using the existing option.

Mixup training explicitly disables Keras XLA/JIT compilation because TensorFlow's
`RandomGamma` operation used for Beta sampling has no `XLA_GPU_JIT` kernel.
Training still uses normal graph-mode GPU execution. This also applies during
warmup: XLA would otherwise compile both branches of the mixup condition. Loading
an augmented mixup checkpoint keeps this restriction. Inference exports and
training with mixup disabled retain the normal compilation behavior.

Run the focused checks from `stm32ai-modelzoo-services` in the TF environment:

```sh
python -m unittest discover -s audio_event_detection/tests -p 'test_mixup*.py' -v
python -m unittest discover -s audio_event_detection/tests -p test_rejection_accuracy.py -v
```

</details></ul>
<ul><details open><summary><a href="#2-10">2.10 Training setup</a></summary><a id="2-10"></a>
 
The training setup is described in the `training` section of the configuration file, as illustrated in the example below.

```yaml
training:
  fine_tune: False # Set to True if you want to fine-tune a pretrained model from the zoo
  dropout: 0 # Set to a float >0 to add dropout to the last layer of the model
  batch_size: 16
  epochs: 50 # Number of epochs to run 
  resume_training: # Optional, use to resume a training from a previous experiment.
  optimizer:
    Adam:  # Use the ADAM optimizer with learning rate 0.001
      learning_rate: 0.001
  callbacks:          # Use the ReduceLROnPlateau Keras callback
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 100
      min_lr: 1.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60

```

Transfer learning is covered in section 5 of the [main README](./README_OVERVIEW.md).

The `batch_size` and `epochs` attributes are mandatory.

The `dropout` attribute is optional. By default, no dropout layer is inserted in the model.

All the Keras optimizers are supported. If you are not passing any argument to the optimizer, you may write it on one line. For example: "optimizer: Adam".

The `callbacks` subsection is optional. All the Keras callbacks are supported. Note that several callbacks are built-in and cannot be redefined, including ModelCheckpoint, TensorBoard and CSVLogger. 

A variety of learning rate schedulers are provided with the Model Zoo. If you want to use one of them, just include it in the `callbacks` subsection. Refer to [the learning rate schedulers README](../../common/training/lr_schedulers_README.md) for a description of the available callbacks and learning rate plotting utility.

The best model obtained at the end of the training is saved in the `tf/src/experiments_outputs/\<date-and-time\>/saved_models` directory and is called `best_model.keras` (see section 1.3 of the [main README](./README_OVERVIEW.md)). Make sure not to use the 'best_augmentation_model.keras' file for deployment or evaluation as it includes the data augmentation layers.
For more details on what each parameter does, please refer to section 3.9 of the [main README](./README_OVERVIEW.md)

</details></ul>
</details>
<details open><summary><a href="#3"><b>3. Train your model</b></a></summary><a id="3"></a>

Run the following command, from the [UC](../) directory:

```bash
python stm32ai_main.py
```

</details>
<details open><summary><a href="#4"><b>4. Model evaluation</b></a></summary><a id="4"></a>

After training is completed, your model will be evaluated on the validation set.
Additionally, if you have provided a test set (see section <a href="#2.5"> 2.5 - Dataset specification </a>), the model will also be evaluated on the provided test set.

Two kinds of accuracies will be reported : patch-level accuracy, and clip-level accuracy.
As we explained in section <a href="#2.8"> 2.8 Audio feature extraction (frequency domain preprocessing) </a>, each audio clip is converted to a spectrogram and split into patches before being passed to the model.

Once the model has made predictions on each patch, we have a predicted label vector per patch, and so we can compute the accuracy patch-per-patch : this is patch-level accuracy.
We can also aggregate the predictions based on which audio clip each patch belonged to, giving us a single predicted label vector for each audio clip. These are used to compute clip-level accuracy.

Because clip-level accuracy aggregates several predictions, is it typically higher than patch-level accuracy.

</details>
<details open><summary><a href="#5"><b>5. Visualize training results</b></a></summary><a id="5"></a>

All training artifacts, figures, and models are saved under the output directory specified in the config file, like so : 

```yaml
hydra:
  run:
    dir: ./tf/src/experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```
By default, the output directory is `tf/src/experiments_outputs/<date_time_of_your_run>/`(../experiments_outputs). Note that this directory will NOT exist before you run the model zoo at least once.

This directory contains the following files : 
- The .hydra folder contains Hydra logs
- The logs folder contains Tensorboard logs, as well as a train_metrics.csv file containing the training metrics for each epoch.
- The saved_models directory contains the output float models (if there are any)
  - best_augmented_model.keras is the float model that obtained the best validation accuracy, with the data augmentation layers still attached.
  - last_augmented_model.keras is the float model obtained in the last epoch, with the data augmentation layers still attached
  - best_model.keras is the float model that obtained the best accuracy without any of the data augmentation layers. It is ready to quantize.
- stm32ai_main.log is a text log of the events that happened during this run of the model zoo. 
- Several confusion matrices, as well as plots of the loss & validation accuracy curves during training are included.

For more details on the list of outputs, and the structure of the output directory, please consult section 1.2 of the [main README](./README_OVERVIEW.md).

</details>
<details open><summary><a href="#6"><b>6. Run tensorboard</b></a></summary><a id="6"></a>

To visualize the training curves logged by tensorboard, go to the output directory (by default, `tf/src/experiments_outputs/<date_time_of_your_run>/`) and run the following command:

```bash
tensorboard --logdir logs
```

And open the URL `http://localhost:6006` in your browser.

</details>
<details open><summary><a href="#7"><b>7. Run MLFlow</b></a></summary><a id="7"></a>

MLflow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and for visualizing results.
To view and examine the results of multiple trainings, you can simply access the MLFlow Webapp by running the following command from the `./tf/src/experiment_outputs/` directory:
```bash
mlflow ui
```
And open the given IP adress in your browser.

</details>
