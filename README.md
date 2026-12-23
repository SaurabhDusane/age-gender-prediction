# Demographic Analysis from Faces (prototype)

Code for a pipeline that finds faces in an image or video, follows them from frame to frame, and estimates age, gender, emotion and other attributes for each one. It comes with a FastAPI service, a PostgreSQL schema and a Next.js dashboard.

**The structure is in place, but it doesn't give usable predictions yet.** The repository has no trained weights for the attribute models, and the age step stops with an error when it runs inside the pipeline. No accuracy or speed has been measured, so none is claimed here.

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

Estimating age, gender or ethnicity from a face is error-prone, and the errors usually fall more heavily on some groups than others. Gender here is only "male" or "female", which doesn't describe everyone. Don't use this code to make decisions about people.

**What the code does today**
- Records whether consent was given for a session, but doesn't check it before analyzing a face
- Writes an audit entry when a result is saved
- Lets you delete a saved face or session through the API

**What it doesn't do yet**
- Anonymize data or delete it after a set time. Both are settings in `config/config.yaml` that nothing reads.
- Measure bias. There is a notebook and a database table for it, but no results.

If you build on it, get consent before analyzing anyone, and check the privacy laws that apply to you, such as GDPR or CCPA.

## Next steps

- [ ] Fix the age model's input size and the order of the face search routes
- [ ] Add trained weights with a clear source and license, and stop when they fail to load
- [ ] Measure accuracy on UTKFace and FairFace, overall and for each group
- [ ] Refuse to analyze a session that has no recorded consent
- [ ] Replace the dashboard's placeholder numbers with measured ones

## Built with

Python, PyTorch, OpenCV, Ultralytics YOLOv8, InsightFace, MediaPipe, FastAPI, PostgreSQL, Redis, Next.js and Docker.

## License

MIT. See [LICENSE](LICENSE).
