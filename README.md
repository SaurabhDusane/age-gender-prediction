# Demographic Analysis from Faces (prototype)

Code for a pipeline that finds faces in an image or video, follows them from frame to frame, and estimates age, gender, emotion and other attributes for each one. It comes with a FastAPI service, a PostgreSQL schema and a Next.js dashboard.

**The pipeline doesn't give usable predictions yet.** It has no trained weights for its attribute models, and its age step stops with an error. Separately, there is now a small model for age group and gender that has been [trained and measured](#a-trained-model-measured). It isn't connected to the pipeline.

## What's here

| Part | State |
| --- | --- |
| Face detection | YOLOv8, RetinaFace or OpenCV. Needs a face model that you supply (see below). |
| Age, gender, emotion and ethnicity | Network definitions and prediction code. **No trained weights.** |
| Face embeddings | InsightFace |
| Landmarks | MediaPipe |
| Quality checks | Blur, brightness, pose and occlusion |
| Tracking and smoothing | Matches faces by overlap and steadies values over five frames |
| API | FastAPI: image analysis, live video, saved faces and sessions |
| Storage | PostgreSQL for results. A Redis connection is set up but not used yet. |
| Dashboard | Next.js: live video, face gallery and statistics. **Its performance panel shows random numbers.** |

## A trained model, measured

`training/train_fairface.py` trains one small network (MobileNetV3, 3 million parameters) for age group and gender on [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) (Karkkainen and Joo, 2021, CC BY 4.0). Training took about 25 minutes on 4 CPU cores. **The pipeline doesn't use this model yet**, and its weights aren't in the repository: the script makes them.

Tested on FairFace's official validation split, 10,954 faces that were not used for training:

| | Correct | 95% interval | Always guessing the most common |
| --- | --- | --- | --- |
| Gender | 91.8% | 91.3 to 92.3% | 52.9% |
| Age group, out of nine | 57.6% | 56.6 to 58.5% | 30.1% |

The age group is right or one group off for 95.2% of the faces.

**The errors are not spread evenly.** Gender is wrong for 17.8% of Black women and 4.4% of Middle Eastern men. That isn't for lack of examples: FairFace's training split has 6,137 Black women and 6,369 Middle Eastern men.

| Group in FairFace | Gender, men | Gender, women | Age group, men | Age group, women |
| --- | --- | --- | --- | --- |
| East Asian | 92.0% | 91.7% | 60.1% | 62.6% |
| Indian | 93.5% | 92.3% | 56.2% | 55.3% |
| Black | 88.4% | 82.2% | 54.8% | 53.2% |
| White | 93.5% | 91.1% | 55.7% | 58.1% |
| Middle Eastern | 95.6% | 94.7% | 61.4% | 59.9% |
| Latino or Hispanic | 92.4% | 93.5% | 59.0% | 56.9% |
| Southeast Asian | 92.2% | 92.3% | 57.7% | 56.8% |

Gender is also harder for children and teenagers, and age is hardest for teenagers and people over 70:

| Age | Faces | Gender | Age group |
| --- | --- | --- | --- |
| 0 to 2 | 199 | 77.4% | 70.3% |
| 3 to 9 | 1,356 | 80.7% | 83.0% |
| 10 to 19 | 1,181 | 82.5% | 38.0% |
| 20 to 29 | 3,300 | 95.0% | 70.7% |
| 30 to 39 | 2,330 | 95.8% | 49.2% |
| 40 to 49 | 1,353 | 96.3% | 41.4% |
| 50 to 59 | 796 | 95.1% | 45.2% |
| 60 to 69 | 321 | 92.8% | 46.1% |
| 70 and over | 118 | 88.1% | 39.8% |

These are cropped faces from one dataset, trained and tested once. Expect lower scores on other photos and on video. All figures are in [`training/results.json`](training/results.json).

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Input Stream (Video/Camera)              │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Face Detection (YOLOv8/RetinaFace)             │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Quality Assessment & Filtering                  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  Face Alignment & Preprocessing              │
└──────────────────────┬──────────────────────────────────────┘
                       │
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
    ┌──────────────┐   ┌──────────────────┐
    │ Age Ensemble │   │ Gender Classifier│
    └──────┬───────┘   └────────┬─────────┘
           │                    │
           └────────┬───────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Facial Attributes     │
         │  - Emotion             │
         │  - Landmarks           │
         │  - Accessories         │
         │  - Ethnicity           │
         └──────────┬─────────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Face Embeddings       │
         │  (ArcFace/InsightFace) │
         └──────────┬─────────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Tracking & ReID       │
         └──────────┬─────────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Temporal Smoothing    │
         └──────────┬─────────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Database Storage      │
         │  PostgreSQL            │
         └──────────┬─────────────┘
                    │
                    ▼
         ┌────────────────────────┐
         │  Analytics Dashboard   │
         └────────────────────────┘
```

## Known problems

1. **Age estimation fails inside the pipeline.** One of its two networks is built for 64 × 64 images and is given 224 × 224 ones.
2. **Trained weights are missing.** `scripts/download_models.py` only fetches the face detector, and that link no longer works. Without a face model, the code falls back to a general object detector, whose boxes aren't faces. If an attribute model's weights are missing or don't load, the code carries on without a warning and its predictions mean nothing.
3. **InsightFace is required.** The fallback for face embeddings imports a network that torchvision doesn't have.
4. **Face search isn't reachable.** `/faces/{face_id}` is declared before `/faces/search` and catches its requests, which also breaks the dashboard's gallery.
5. **The dashboard's frame rate, latency, GPU and memory figures are random numbers**, there as placeholders.
6. **In the settings but not built:** TensorRT, ONNX and the third age model.

## Setup

[SETUP.md](SETUP.md) has the full steps. In short:

```bash
git clone https://github.com/SaurabhDusane/age-gender-prediction.git
cd age-gender-prediction
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You then need to put trained weights in `models/`. The file names are in `src/models/`, and the download script lists where some of them can be found.

### Tests

```bash
pytest tests/test_models.py
```

These 8 tests pass. They check that each model loads and returns the right kind of answer, using random images. They don't measure accuracy, and they test the age model without the network that fails. `tests/test_pipeline.py` also needs InsightFace.

## Responsible use

Estimating age, gender or ethnicity from a face is error-prone, and the errors usually fall more heavily on some groups than others, as they do in the results above. Gender here is only "male" or "female", which doesn't describe everyone. Don't use this code to make decisions about people.

**What the code does today**
- Records whether consent was given for a session, but doesn't check it before analyzing a face
- Writes an audit entry when a result is saved
- Lets you delete a saved face or session through the API

**What it doesn't do yet**
- Anonymize data or delete it after a set time. Both are settings in `config/config.yaml` that nothing reads.
- Measure bias in its own models. Only the separate model above has results for each group.

If you build on it, get consent before analyzing anyone, and check the privacy laws that apply to you, such as GDPR or CCPA.

## Next steps

- [ ] Fix the age model's input size and the order of the face search routes
- [x] Train a model for age group and gender and measure it on FairFace, overall and for each group
- [ ] Use that model in the pipeline, and stop when weights are missing or fail to load
- [ ] Test it on a second dataset, such as UTKFace
- [ ] Refuse to analyze a session that has no recorded consent
- [ ] Replace the dashboard's placeholder numbers with measured ones

## Built with

Python, PyTorch, OpenCV, Ultralytics YOLOv8, InsightFace, MediaPipe, FastAPI, PostgreSQL, Redis, Next.js and Docker.

## License

MIT. See [LICENSE](LICENSE).
