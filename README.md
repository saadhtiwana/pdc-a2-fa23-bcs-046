# Food-101 retraining pipeline

PDC (CSC334) Assignment 2 by Malik Saad Hayat, FA23-BCS-046, BCS-7.

A ResNet-50 food classifier (101 classes) that is trained on two GPUs, served from a Docker container on EC2, and retrained and redeployed by Jenkins whenever a new data batch is pushed to this repository.

## Architecture

```mermaid
flowchart LR
    A[git push<br/>data/batch_XX.csv] -->|webhook| B[Jenkins<br/>EC2]
    B -->|dataset version +<br/>kernels push| C[Kaggle<br/>GPU T4 x2]
    C -->|model.pt +<br/>metrics.json| D{better than the<br/>running model?}
    D -->|no| E[model rejected<br/>nothing changes]
    D -->|yes| F[Docker Hub<br/>latest + build-N]
    F --> G[food101 container<br/>EC2, port 8000]
```

## Results

| | |
|---|---|
| Model | ResNet-50, ImageNet weights, PyTorch DDP, mixed precision, 256x256 |
| Data | 70,700 training and 20,200 test images (`split.py`, my own seed) |
| First training | 18 epochs on 2 x T4 in 78.0 minutes |
| Top-1 accuracy on `test.txt` | 84.28% |
| One epoch on 1 GPU / 2 GPUs | 295.3 s / 156.8 s |
| Speedup | 1.88x (94% efficiency) |

These are the numbers of the first model. `/accuracy` always describes the model that is being served now.

## API

```
curl http://54.165.14.97:8000/accuracy
curl -F image=@pizza.jpg http://54.165.14.97:8000/predict
```

`GET /accuracy` returns the `metrics.json` that was packed into the image with the model:

```json
{"accuracy": 0.8428, "model_version": "build-0", "trained_on_batch": "none", "gpus": 2, "train_minutes": 78.0, "student_id": "FA23-BCS-046"}
```

`POST /predict` takes a multipart field called `image` and returns `{"label": "pizza", "confidence": 0.93}`. Files that are not images get a 400.

The app imports its preprocessing from `kaggle/train.py`, so an image is prepared in exactly the same way as in the test evaluation.

## How retraining works

1. A push triggers the Jenkins job through the GitHub webhook. It looks for a CSV that was added or changed in `data/`. If there is none, it prints "no new batch" and stops.
2. The batch is uploaded as a new version of a private Kaggle dataset, and `train.py` is started on GPU T4 x2.
3. `train.py` loads the last deployed model and trains 5 more epochs on the batch plus 30,000 random images from `train.txt`, then tests on all of `test.txt`.
4. Jenkins compares the new accuracy with `/accuracy` of the running app.
   - Better: the image is built and tried on a private port, pushed as `latest` and `build-N`, the model is saved as the new checkpoint, and the container is replaced. The log ends with "model deployed".
   - Not better: the log says "model rejected" and nothing changes.

A batch file has the columns `image_id,label`, for example `apple_pie/1005649,apple_pie`. The class is always taken from `label`.

## Repository

| Path | |
|---|---|
| `config/FA23-BCS-046.json` | seed and split fractions |
| `split.py`, `train.txt`, `test.txt` | the split |
| `data/` | data batches |
| `kaggle/train.py` | first training, retraining and the 1-GPU / 2-GPU benchmark |
| `kaggle/kernel-metadata.json` | Kaggle settings (GPU, internet, datasets) |
| `app/`, `Dockerfile` | FastAPI app |
| `jenkins/build-step.sh` | copy of the "Execute shell" step of the Jenkins job |
| `tests/` | edge cases of the build step, the batch reader and the API |
| `tools/grader_sim.py` | end-to-end check of the whole pipeline |

The model and the images are not in this repository. Kaggle and Docker Hub credentials are kept in Jenkins Credentials only.

## Running the checks

```
python split.py config/FA23-BCS-046.json <food-101 folder with meta/> .
python tests/test_batch.py
bash tests/test_build_step.sh
python tests/test_api.py http://54.165.14.97:8000
python tools/grader_sim.py
```
