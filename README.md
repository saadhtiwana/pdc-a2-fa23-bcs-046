# PDC Assignment 2: Food-101 retraining pipeline

Malik Saad Hayat, FA23-BCS-046, BCS-7 (CSC334)

A ResNet-50 is trained on Kaggle (GPU T4 x2, PyTorch DDP), served with FastAPI in Docker on an EC2 VM, and retrained by Jenkins every time a new batch is pushed to `data/`.

```
git push data/batch_XX.csv -> GitHub webhook -> Jenkins -> Kaggle (T4 x2) -> accuracy gate -> Docker Hub -> EC2 container
```

| Path | What it is |
|---|---|
| `config/FA23-BCS-046.json` | my config (seed and split fractions) |
| `split.py`, `train.txt`, `test.txt` | my split: 70,700 train and 20,200 test images |
| `data/` | batch files with columns `image_id,label` |
| `kaggle/train.py` | first training, retraining and the 1-GPU vs 2-GPU benchmark |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings |
| `app/`, `Dockerfile` | the web app |

## Split

```
python split.py config/FA23-BCS-046.json <food-101 folder with meta/> .
```

## API (port 8000)

```
curl http://<vm-ip>:8000/accuracy
curl -F image=@pizza.jpg http://<vm-ip>:8000/predict
```

`/accuracy` returns the `metrics.json` that was packed with the model. Accuracy is top-1 on `test.txt`, which is never used for training.

## Retraining

Jenkins takes the batch file from the latest commit, uploads it to a private Kaggle dataset, and runs `train.py` again. It loads the last model and trains 5 epochs on the batch plus 30,000 random images from `train.txt`. If the new accuracy is higher than the running app's, the image is pushed as `latest` and `build-N` and the container is replaced ("model deployed"). Otherwise nothing changes ("model rejected").
