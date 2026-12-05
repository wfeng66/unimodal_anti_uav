# MMAUD RGB-to-3D Prism Localization Baselines

A small, modular PyTorch baseline for predicting the 3D Leica-tracked prism position
from an MMAUD synchronized, horizontally combined two-camera image. It supports
`--model yolo`, `--model detr`,
`--model dinov2`, and `--model dino-drone`. It is intentionally a first-stage
single-frame RGB regression benchmark; it does not implement tracking, temporal
fusion, or multimodal fusion.

## 1. Important MMAUD data facts

The public MMAUD release separates V1 sensor recordings, V1 ground-truth bags,
and extracted V1 filesystem data. V1 includes five recordings (Avata, M300,
Mavic2, Mavic3, and Phantom4/Pham4 in different release listings). The dataset
also supplies two camera streams, LiDAR, radar, audio, and Leica tracking.
The V1 source data is distributed as ROS1 bags and as extracted PNG/NumPy
files. Refer to the official project and Hugging Face dataset card for the
current file inventory and download instructions:

- https://github.com/ntu-aris/MMAUD
- https://huggingface.co/datasets/Yuan-Shenghai/MMAUD

The current Hugging Face release describes the V1 extracted filesystem as
33,200 PNG images and 43,586 NumPy arrays. It also provides calibration
resources, including camera parameter YAML files, reports, CAD/STL files,
and a calibration archive. File naming and timestamp conventions should be
taken from the exact V1 sequence export being used; do not infer timestamp
semantics from filenames without checking the extraction metadata.

**Important:** The official calibration overview states that camera intrinsics
are supplied, while V1 still requires trajectory-based spatial alignment to
Leica. The calibration materials are initial information; the inter-sensor
extrinsics should be estimated/refined using paired calibration/trajectory
data. See the calibration documentation before declaring the target frame.

The original MMAUD sensor page includes Leica pose ground truth and explains
that the prism is offset from the platform body. Its evaluation tutorial
explicitly compensates body-to-prism displacement and synchronizes trajectories
before comparing positions. Therefore, the label must be the **prism position**,
not a body-center position, and must be paired to the camera frame timestamp.

## 2. Dataset loading and timestamp association

Training reads the extracted V1 filesystem directly; no CSV manifest is
required. The default data root is `I:\Data\Anti-UAV\MMAUD\v1` on Windows and
`/mnt/i/Data/Anti-UAV/MMAUD/v1` on WSL/Linux. Windows drive paths passed to
`--data-root` are translated to the conventional `/mnt/<drive>/...` WSL path.
You can also pass the actual mount path explicitly. The root can point either
to the directory containing `v1` or directly to `v1`. For each recording, the
script reads PNGs from
`<v1>/<recording>/usb_cam_image_raw/decoded/` and finds the matching
relative-Leica timestamp index at
`<v1>/<date>_<recording>/leica_point_relative/timestamps.csv`.

Image and Leica timestamps are nanoseconds encoded in the filename and
`timestamp_ns` CSV column. The nearest annotation is used only when it is
within 100 ms by default (`--max-sync-delta-ms`). Its JSON
`annotation.point` supplies the prism's relative Leica-frame XYZ coordinates.
Images without a nearby annotation are skipped; a split with no synchronized
images is an error. The script does not read ROS bags, use absolute Leica
coordinates, undistort images, or estimate camera extrinsics.

The `--val` and `--test` options take recording names (comma-separated if
needed); every other discovered recording is used for training. Splitting is
by whole recording to avoid leakage between adjacent frames. For example,
`--val avata --test m300` holds those recordings out and trains on the rest.

## 3. Coordinate frame and calibration

This benchmark uses relative Leica coordinates in meters. The default metadata
label is `leica_relative`; change `--coordinate-frame` only when the labels have
actually been transformed into another frame.

### Do intrinsics/extrinsics improve RGB-only regression?

They are useful, but they do not automatically improve a CNN/ViT merely by
being present on disk.

- **Intrinsics** describe the camera projection and distortion. MMAUD's camera
  calibration documentation describes an omni + radtan camera model at
  1280 x 960. A standard pinhole undistortion routine must not be assumed to
  implement this model correctly. For this initial baseline, images are resized
  directly; camera undistortion is not silently applied.
- **Extrinsics** map points between sensor coordinate frames. For V1, the
  Leica/world-to-camera or camera-to-Leica relationship needs to be estimated
  from temporally paired trajectories/calibration data. The transform direction,
  axis convention, and units must be recorded explicitly.
- For an RGB-only network trained to predict Leica-frame coordinates, calibrated
  extrinsics are primarily needed to create correctly aligned labels and to
  validate the coordinate frame. They are not an additional input feature.
- A later, controlled variant could predict camera-frame coordinates and
  transform predictions into Leica/world coordinates, or use calibrated
  projection/geometric features. Keep that out of the first baseline so that
  the initial model comparison remains a plain image-to-coordinate regression.

The prism/body offset matters. Use prism-centered Leica ground truth, or apply
the documented body-to-prism rigid transform with the correct pose/orientation.
Do not compare a body-center prediction with prism-center labels.

## 4. Models

| CLI name | Implementation | Default checkpoint |
|---|---|---|
| `yolo` | Ultralytics YOLO26 detection backbone + feature pyramid with a new 3-value regression head | `yolo26n.pt` |
| `detr` | Hugging Face DETR encoder-decoder; first learned decoder query feeds a 3D regression MLP | `facebook/detr-resnet-50` |
| `dinov2` | Hugging Face DINOv2 ViT; CLS token feeds a 3D regression MLP | `facebook/dinov2-base` |
| `dino-drone` | Pretrained DINOv2 ViT-S/14 features from blocks 2, 5, 8, and 11; DINOFPN-style P3/P4/P5 pyramid feeds a 3D regression MLP | `facebook/dinov2-small` |

The YOLO adapter loads the pretrained detection model, retains its pretrained
backbone and feature-pyramid layers, removes the detection head, and attaches a
new randomly initialized 3D regression head. The pretrained layers are frozen
for the first `--freeze-pretrained-epochs` epochs (default 5), then all layers
are unfrozen for the remaining epochs. Set this option to `0` to fine-tune the
entire model from the first epoch. The same freeze/unfreeze schedule applies to
the pretrained DETR and DINOv2 encoders, including `dino-drone`. `dino-drone`
loads its DINOv2 backbone with `AutoModel.from_pretrained`, fuses the four intermediate spatial feature
maps, and globally pools P3/P4/P5 before its new 3D regression head. The
detector's box/class head is replaced because this MMAUD task predicts one 3D
prism coordinate per image, not 2D boxes. Use `--checkpoint` to select another
compatible pretrained DINOv2 checkpoint.

The `--2cam` option controls how every model uses the two camera views. The
image is split at its horizontal midpoint; each view is resized without
changing its aspect ratio and padded to the square `--image-size` canvas.
Fisheye undistortion is not applied.

| `--2cam` | Behavior |
|---|---|
| `cat` (default) | Run both views through the shared model and concatenate their learned features before one 3D regression head. |
| `ind` | Treat left and right views as independent samples with the same coordinate target; validation/test metrics are per view. |
| `left` / `right` | Use only the selected camera view. |
| `mean` | Predict each view separately with shared weights and average the two XYZ outputs; loss and evaluation use the averaged coordinate. |
| `cmb` | Treat the original combined frame as one image and resize it directly to the square input, matching the old behavior (including aspect-ratio distortion). |

All models output three normalized continuous values. The target mean and
standard deviation are calculated from the training split only. Predictions
are converted back to the declared coordinate units before evaluation.

## 5. Split integrity and held-out test protocol

The recordings specified with `--val` and `--test` are held out; all remaining
recordings are used for training.

- Recording sequence IDs must be disjoint across train, validation, and test.
- The validation split selects the best checkpoint.
- The test dataset is instantiated and evaluated only after training ends and
  the best validation checkpoint has been restored.
- Test metrics are never used for gradient updates, early stopping, or model
  selection.

Do not create random frame-level splits: adjacent frames from the same flight
are temporally correlated and can cause serious leakage.

## 6. Install

Use a clean Python environment with a PyTorch build matching your CUDA runtime.
Then:

```bash
python -m pip install -r requirements.txt
```

Install the requirements after installing a PyTorch build appropriate for your
platform. `torch` and `torchvision` are listed in `requirements.txt`, but keep
their CUDA builds aligned with your installed NVIDIA driver/CUDA runtime.
PyTorch implements the acoustic waveform, STFT, Mel, and MFCC preprocessing
directly; separate `librosa` or `torchaudio` packages are not required.

Mamba is Linux/CUDA-only. The Linux requirements add `causal-conv1d`,
`mamba-ssm`, and the CUDA extension build tools. Configure `CUDA_HOME` and
ensure a CUDA-enabled PyTorch build is active before installation. Windows
and CPU-only environments install the remaining requirements but cannot use
the `mamba` encoder:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -m pip install -r requirements.txt
```

Model checkpoints are downloaded by their respective libraries on first use.

## 7. Train

```bash
python train.py \
  --model yolo \
  --val avata \
  --test m300 \
  --epochs 50 \
  --freeze-pretrained-epochs 5 \
  --batch-size 16 \
  --learning-rate 0.0001 \
  --device auto
```

The default results file is named
`results/<model>_<test-split>_<2cam>_<month>_<year>.csv`, for example
`results/yolo_m300_cat_11_2026.csv`. Pass `--results-csv` to override that path.

Run the four validation folds with Mavic3 held out for testing:

```bash
bash run_mavic3_cross_validation.sh
```

By default this uses YOLO. Set `MODEL=detr`, `MODEL=dinov2`, or
`MODEL=dino-drone` to run a different method; extra training options can be
passed after the script name. Avata,
M300, Mavic2, and Pham4 rotate as validation sequences, with all other
non-test recordings used for training. The four runs append to the same
`<model>_mavic3_<2cam>_<month>_<year>.csv` file.

`--data_path` can point to another extracted dataset root. `--data-root` is
also accepted as an equivalent spelling.

Change the model:

```bash
python train.py --model detr --data-root /path/to/MMAUD --val avata --test m300
python train.py --model dinov2 --data-root /path/to/MMAUD --val avata --test m300
python train.py --model dino-drone --data-root /path/to/MMAUD --val avata --test m300
python train.py --model dino-drone --2cam mean --data-root /path/to/MMAUD --val avata --test m300
```

Useful options:

```text
--checkpoint          Override the model's default pretrained checkpoint
--2cam                cat, ind, left, right, mean, or cmb (default: cat)
--data_path           Dataset root (default depends on Windows vs. WSL/Linux)
--data-root           Alias for --data_path
--val                 Comma-separated validation recording names
--test                Comma-separated test recording names
--max-sync-delta-ms   Maximum image/Leica timestamp difference (default: 100)
--freeze-pretrained-epochs
                      Freeze pretrained layers initially (default: 5; 0 disables)
--early-stopping-patience
                      Stop after this many epochs without validation-loss
                      improvement (default: 10)
--train-split         Internal training label (default: train)
--val-split           Internal validation label (default: val)
--test-split          Internal test label (default: test)
--coordinate-frame    Metadata describing x/y/z frame (default: leica_relative)
--coordinate-unit     Coordinate unit (default: m)
--image-size          Square input resolution (default: 224)
--output-dir          Checkpoint/config output directory
--results-csv         Append-only experiment CSV (default is named by method,
                      test split, month, and year)
--device              auto, cpu, or cuda
```

## 8. Outputs and CSV

Each run writes:

- Best validation checkpoint (`*_best.pt`)
- Full run configuration JSON (`*_config.json`)
- One appended row in the model/test/camera-mode/month/year results CSV (default)

The CSV includes model/checkpoint, machine/GPU/CPU/RAM, training hyperparameters,
two-camera mode, dataset version and split names, coordinate frame/unit,
total/trainable parameter counts, training time, batch-1 inference latency/FPS,
peak CUDA allocated/reserved memory, sample counts, and final held-out test
metrics.

When appending to a results CSV created before `two_camera_mode` was added, the
header is migrated and existing rows are preserved with that new field blank.

Metrics (meters):

- Mean Euclidean distance error
- Median Euclidean error
- 95th-percentile Euclidean error
- Coordinate-wise MAE for x, y, z
- 3D RMSE and maximum Euclidean error

Inference latency is measured for model forward only, batch size 1, after warm-up;
it excludes image decoding and resizing. GPU memory fields are blank on CPU runs.
System RAM is recorded separately when `psutil` is available.

## 9. Tests

Run:

```bash
pytest -q
```

- Tests cover coordinate metrics/statistics, relative-Leica timestamp matching,
  and pretrained-layer freeze/unfreeze behavior. They do not download model
  checkpoints; run a real-model smoke test after installing dependencies.

## 10. Known limitations of this first version

1. Raw ROS bag extraction is not implemented; training expects the extracted
   decoded image and relative-Leica timestamp/annotation files.
2. Camera-specific omni + radtan undistortion is not implemented.
3. V1 Leica/camera extrinsic estimation is not implemented.
4. This is single-frame RGB regression, not trajectory estimation.
5. Only one prism position is predicted per frame.
6. The CSV records the selected checkpoint identifier/path, but the exact
   downloaded model-file hash is not yet captured.

## 11. Dataset citation and license

Please cite the MMAUD ICRA 2024 paper when using the dataset:

Yuan et al., “MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern
Miniature Drone Threats,” IEEE International Conference on Robotics and
Automation (ICRA), 2024, pp. 2745–2751.
DOI: https://doi.org/10.1109/ICRA57147.2024.10610957

The dataset is released under CC BY-NC-SA 4.0 according to the current dataset
card. Check the dataset terms before redistribution or commercial use.

## 12. Acoustic training

`acoustic_train.py` trains acoustic-to-3D regressors from MMAUD V1's four
timestamped audio streams. It keeps whole recordings separate between training,
validation, and test, selects the checkpoint using validation loss, and
evaluates the held-out test recording only after training. The separate
`--model gcc-phat` mode performs direct TDOA / hyperbolic multilateration
without training a neural network. `--model svr` and `--model rf` fit classical
multi-output SVR / Random Forest regressors on MFCC features (CPU).
Use `--lr` (or `--learning-rate`) to set the AdamW learning rate; the default is
`1e-4`.

`--model bilstm` ports the MMAUD `SpatialAudioYOLORegressor` BiLSTM backbone
(Linear+LayerNorm+BiLSTM×8 → AxisDecouplingNeck → three YOLO-style axis heads)
and keeps only the 3D location path. It forces `--repr mfcc` and defaults to the
production MFCC recipe: 0.5 s windows, `n_fft=2048`, `hop_length=512`,
`n_mels=128`, `n_mfcc=40`, with per-mic MFCC z-scoring estimated on the train
loader before optimization.

Additional table baselines (representation is forced to the matching default):

| `--model` | Default `--repr` | Notes |
|---|---|---|
| `soundnet` | `wave` | SoundNet-style 1D CNN on raw 4-mic waveforms |
| `wav2vec2` | `wave` | wav2vec 2.0 encoder + xyz head; optional `--pretrained` |
| `seldnet` | `stft` | SELDNet-style CRNN on multichannel STFT |
| `resnet` | `stft` | Spectrogram ResNet on multichannel STFT |
| `panns` | `mel` | PANNs CNN14-style mel encoder |
| `ast` | `mel` | Audio Spectrogram Transformer-style encoder; optional `--pretrained` |
| `svr` | `mfcc` | sklearn multi-output RBF SVR (CPU) |
| `rf` | `mfcc` | sklearn Random Forest regressor (CPU); `--n-estimators` default 200 |
| `mlp` | `gcc-phat` | MLP on multichannel GCC-PHAT / TDOA features |

Mel+LSTM is already available as `--model lstm --repr mel`. Hyperbolic
multilateration is `--model gcc-phat`.

The extracted `AudioData` payloads are MP3 frames stored as `uint8` NumPy
arrays. Their MPEG-1 Layer III headers identify a 48 kHz encoded rate; the
paper reports 41.8 kHz, so the trainer decodes at the MP3 rate and resamples to
41.8 kHz by default. Audio timestamps are ROS publication/record times, not
exact first-sample capture timestamps. MP3 frames are decoded to mono per mic
stream; the resulting model input has four mic channels. Decoded PCM is cached
under `runs/mmaud_acoustic/audio_cache/`.

The `--repr` option selects the model input representation (default:
`gcc-phat`):

| Value | Representation |
|---|---|
| `wave` | Four-channel waveform, patchified into 10 ms temporal tokens. |
| `stft` | Log-magnitude STFT features. |
| `mel` | Log-mel spectrogram features. |
| `mfcc` | DCT coefficients from log-mel features. |
| `gcc-phat` | Pairwise GCC-PHAT correlation features for the six mic pairs. |

Example:

```bash
python acoustic_train.py \
  --model 1dcnn \
  --repr gcc-phat \
  --val avata \
  --test m300 \
  --lr 0.0001 \
  --epochs 100
```

Run the four validation folds with Mavic3 held out for testing:

```bash
bash run_acoustic_mavic3_cross_validation.sh
```

Set `MODEL` to any supported encoder (`1dcnn`, `lstm`, `bilstm`, `mamba`,
`soundnet`, `wav2vec2`, `seldnet`, `resnet`, `panns`, `ast`, `svr`, `rf`, `mlp`,
`gcc-phat`). For free-choice encoders (`1dcnn`, `lstm`, `mamba`), set
`REPRESENTATION=wave|stft|mel|mfcc|gcc-phat` (or pass `--repr`); the CV script
names `results/acoustic_${MODEL}_${REPRESENTATION}_...csv` from that effective
representation. Table baselines and `bilstm` / `gcc-phat` force their matched
representation for both training and the CSV filename (e.g. `soundnet` → `wave`).
Mamba uses the optional `mamba-ssm` package and requires a supported
Linux/CUDA installation; it is imported only when `--model mamba` is selected.
`scikit-learn` is required for `--model svr` and `--model rf`. Use
`--sample-rate` to override the default 41,800 Hz feature rate and
`--window-seconds` to change the acoustic context window.

BiLSTM example:

```bash
python acoustic_train.py \
  --model bilstm \
  --val avata \
  --test m300 \
  --lr 0.0001 \
  --epochs 100
```

Table-baseline examples:

```bash
python acoustic_train.py --model soundnet --val avata --test m300
python acoustic_train.py --model wav2vec2 --pretrained --val avata --test m300
python acoustic_train.py --model seldnet --val avata --test m300
python acoustic_train.py --model panns --val avata --test m300
python acoustic_train.py --model svr --val avata --test m300
python acoustic_train.py --model rf --val avata --test m300
python acoustic_train.py --model mlp --val avata --test m300
```

Direct localization example:

```bash
python acoustic_train.py \
  --model gcc-phat \
  --repr gcc-phat \
  --val avata \
  --test m300
```

This mode timestamp-aligns the four waveform windows, estimates pairwise
delays with GCC-PHAT, and uses the nominal four-microphone geometry from the
MMAUD calibration CAD. Since the audio-channel-to-CAD mapping and the
array-to-`leica_relative` transform are not published, it calibrates the
channel mapping, channel timing offsets, and rigid transform independently for
each validation and test recording. By default, the first 20% of each such
recording is used for this calibration; these labeled samples are excluded
from reported metrics. The requested fraction must provide at least six
calibration samples and leave at least one scored sample, otherwise the run
fails with an explanatory error. Change the fraction with
`--calibration-fraction`. The calibration details are written beside the run
configuration. Consequently, test metrics describe the remaining segment
after per-recording calibration, not a fully zero-shot evaluation. `--model
gcc-phat` defaults to 0.2-second windows and a 20 ms audio/label synchronization
limit; override these with `--window-seconds` and `--max-sync-delta-ms`.
It runs on CPU and does not create a trained checkpoint; the learned models
can still use `--repr gcc-phat` as an input feature.
The position solver rejects windows whose TDOA residual exceeds 0.2 m RMS.
If it reaches its iteration limit below that threshold, the estimate is kept
and the run records a warning and residual summary in the calibration file.
Calibration residuals over 1 ms and rejected windows are also reported; a run
with either condition is marked `completed_with_warnings`, and its metrics use
only accepted scored windows.
