# Exercise-Classification-CNN-LSTM
Project: AI Personal Trainer – Real-Time Workout Recognition with CNN-LSTM

Group Members:

    Aylie Lapierre Nagler, Arsi Kharghani, Idongesit Orok, Tom Yu, Kim Nguyen, Fahad Pasha


Objective:
To build a model that can watch a short video of someone working out and tell which exercise they are doing. We want it to be accurate but also fast enough to run live on a laptop webcam, so it can work like a personal trainer that keeps track of your workout for you.

Data:
We are using the UCF101 dataset (Soomro et al., 2012), which has 13,320 YouTube clips of people doing 101 different actions. We use eight exercise classes: body-weight squats, lunges, push-ups, wall push-ups, pull-ups, handstand push-ups, jumping jacks and jump rope. We added a ninth class, NoAction (people standing, walking or resting between exercises), so the live demo can say "no exercise" instead of always picking one.

UCF101 groups its clips by the original video they came from, so we split the data by group. This way the same person never shows up in both training and testing. The NoAction clips are split by group the same way.

| Split      | Clips | Groups |
|------------|-------|--------|
| Train      | 622   | 8–21 |
| Validation | 171   | 22–25 |
| Test       | 298   | 1–7 |
| Total      | 1,091 |        |

Problem Statement:
When you work out at home, there's no one there to tell you what exercise you're doing, count your reps or correct your form, and most fitness apps make you stop and type things in. We want to fix that by training a model that recognizes the exercise from video on its own. Our goal is at least 88% accuracy with predictions coming in under 0.5 seconds.

Some challenges we expect:
- Some exercises look alike. A squat and a lunge can look almost the same in one frame, and you only see the difference in how the person moves.
- The dataset is small (about 120 clips per class), so the model could overfit.
- If clips from the same video end up in both training and testing, the results would look better than they really are.
- We are training on laptops without GPUs, so we keep the pretrained part of the model frozen to save time.
- The YouTube videos have good lighting and cameras, but our demo will use a webcam in a classroom, so live accuracy will probably be lower.


Results:
We choose between models on the validation set only. The test set is used once, for each final model.

| Model | Notebook | Validation accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| Image LSTM: ResNet50 features, LSTM(256), 16 frames | `05_image_lstm` | 44.4% | 57.7% | 0.564 |
| Pose LSTM: MediaPipe pose features, LSTM(256), 16 frames, mirrored training clips | `06_pose_lstm` | 81.3% | 65.8% | 0.669 |

- The image model fits the training clips almost perfectly but gets about half of new people right. None of the experiment settings beat the base model by more than the spread between random seeds (about 4.5 points).
- Body pose was the change that mattered. It cut the gap between training and validation accuracy from about 0.5 to about 0.13.
- Both models predict in a few milliseconds per clip, far under the 0.5 second limit. Neither reaches the 88% goal.


Repo Layout:

| Folder | What is in it |
|---|---|
| `NOTEBOOKS/` | The notebooks, numbered in the order to run them (table below) |
| `DATA/splits.npz` | The shared train, validation and test split with the labels |
| `DATA/features/` | Saved features for every clip, so nobody has to process the videos again |
| `DATA/noaction_ucf101.zip` | The NoAction clips we made |
| `MODELS/` | The two trained final models and their settings files |
| `DEMO/prototype/` | The live demo app (it has its own README) |
| `SCRIPTS/` | The script that builds the NoAction clips |

| Notebook | What it does |
|---|---|
| `01_data_preparation` | Picks the classes, makes the group split and saves frames |
| `02_CNN_feature_extraction` | Runs the frames through ResNet50 and MobileNetV2 and saves the features |
| `02_pose_feature_extraction` | Finds the body pose in the same frames with MediaPipe and saves the landmarks |
| `04_experiments_input_features_fahad` | Backbone, input resolution, frames per clip and soft voting |
| `04_experiments_recurrent_layers_tom` | Recurrent layer type, hidden units and number of layers |
| `04_experiments_resnet50v2_tom` | ResNet50V2 as the backbone |
| `04_experiments_dropout_optimizer_idongesit` | Dropout placement, dropout rate, optimizer and learning rate |
| `05_image_lstm` | Combines the best settings, checks them over five seeds and tests the final image model |
| `06_pose_lstm` | Pose features instead of image features, and the final pose model |


Setup:

    Notebooks
        Use the course environment: Python 3.7 with TensorFlow 2.1.0, from the course requirements.txt.
        Notebooks 04 to 06 only need DATA/splits.npz and DATA/features/, which are in the repo. They train on CPU in a few minutes each.
        Notebooks 01 and 02 need the UCF101 videos, which are not in the repo. Skip them unless you want to rebuild the features.
        Every experiment notebook starts from the same base model with seed 8. Results can differ by a few points between computers, so compare runs made on the same one.

    Live demo
        The demo uses its own Python 3.12 environment. Follow DEMO/prototype/README.md.
        It loads MODELS/pose_lstm.h5, which is in the repo.


Steps to Completion:

    Preprocessing – done once and shared with the whole team.
        Use OpenCV to pull 32 evenly spaced frames from each clip and resize them to 224×224.
        Run every frame through ResNet50, a CNN that was already trained on ImageNet. It turns each frame into a list of 2048 numbers that describe what's in the picture.
        Run the same frames through MediaPipe pose tracking, which gives 33 body landmarks per frame.
        Save these features so nobody has to process the videos again when running experiments.

    Base Model
        A CNN-LSTM: the LSTM (256 units) reads the ResNet50 features from 16 frames in order and learns how the movement changes. After that comes dropout and a final layer that picks one of the nine classes. We train it with the Adam optimizer (learning rate 0.001) and stop early if the validation loss stops improving.

    Experiments – each team member changes one thing from the base model and checks how it affects accuracy and speed.

| Experiment       | What we change                                        | Why                                           |
|------------------|-------------------------------------------------------|-----------------------------------------------|
| Backbone         | ResNet50 vs. MobileNetV2 vs. ResNet50V2               | A lighter CNN might be fast enough for live use |
| Frames per clip  | 8 vs. 16 vs. 32                                       | More frames show more movement but are slower |
| Input resolution | 112 vs. 224 px                                        | Bigger images take the most computing power |
| Temporal model   | LSTM vs. GRU vs. SimpleRNN; 64 to 384 units; one to three layers | Bigger models can learn more but might overfit |
| Regularization   | Dropout rate and where it goes                        | To help with overfitting |
| Optimizer        | Adam vs. SGD; learning rate                           | How fast and how well the model learns |
| Soft voting      | Averaging predictions over a few windows of the same clip | More stable predictions (Bang & Park, 2024) |
| Pose features    | MediaPipe body landmarks instead of ResNet50 features | Pose describes the movement, not the person or the room |

    Choosing the Final Model
        We pick the version with the best accuracy that can still predict in under 0.5 seconds.
        A change only counts as an improvement if accuracy or macro F1 goes up and the model is still fast enough.
        Close results are repeated with five seeds, because one run on 171 validation clips can move by several points.

    Live Demo
        A desktop app that runs the pose model on a webcam, shows the exercise it sees, counts reps with MediaPipe pose tracking, keeps a workout log, and talks you through the workout.


Evaluation Metrics:
We choose models on the validation set and test each final model once on the same test set.
    Accuracy – how many test clips the model gets right. Goal: 88% or higher.
    Macro F1-score – balances precision and recall across all nine classes equally.
    Confusion matrix – shows which exercises the model mixes up.
    Inference speed – how long one prediction takes. Goal: 0.5 seconds or less.
We show the results for each experiment in before-and-after tables.


Deliverables:
    Proposal (2%) – Due Oct 26, 2026
    Mid-Progress Meeting (8%) – Due Nov 16, 2026
        What we've done so far, experiments and results, problems we ran into, updated timeline, early results with graphs (accuracy/loss curves, confusion matrix), and feedback from the instructor.
    Final Report and Presentation (24%) – Due Dec 14, 2026
        The report covers the problem, the model, what we optimized and why, results compared to the base model, challenges, conclusion and future work.
        The presentation covers the same things with visuals, followed by Q&A.
        One person submits for the whole group.


Timeline:

| Week | Dates          | What's happening |
|------|----------------|------------------|
| 1    | Oct 19–25      | Finalize the plan; research; download UCF101 and make the splits; extract frames and features; set up the repo |
| 2    | Oct 26–Nov 1   | Submit proposal (Oct 26); train the base CNN-LSTM (Oct 29); start experiments (Oct 29) |
| 3    | Nov 2–8        | Everyone pushes at least one experiment result (Nov 8) |
| 4    | Nov 9–15       | Mid-progress slides and figures (Nov 14); finished experiment notebooks pushed and combined (Nov 15) |
| 5    | Nov 16–22      | Mid-progress meeting (Nov 16); make changes based on feedback; pick the final model |
| 6    | Nov 23–29      | Demo app (Nov 24); first report draft (Nov 26); plan the presentation and assign parts (Nov 28) |
| 7    | Nov 30–Dec 6   | Final report draft (Nov 30); finish the demo app (Dec 2); build the final presentation (Dec 6) |
| 8    | Dec 7–13       | Final scripts (Dec 10); 2-hour practice session (Dec 11–13, TBD) |
| —    | Dec 14         | Submit final report and presentation |


References:
Bang, G.-S., & Park, S.-B. (2024). Workout classification using a convolutional neural network in ensemble learning. Sensors, 24(10), 3133. https://doi.org/10.3390/s24103133
Donahue, J., Hendricks, L. A., Guadarrama, S., Rohrbach, M., Venugopalan, S., Saenko, K., & Darrell, T. (2015). Long-term recurrent convolutional networks for visual recognition and description. CVPR, 2625–2634. https://doi.org/10.1109/CVPR.2015.7298878
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR, 770–778. https://doi.org/10.1109/CVPR.2016.90
Paul, S. (2021, May 28). Video classification with a CNN-RNN architecture. Keras. https://keras.io/examples/vision/video_classification/
Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. CVPR, 4510–4520. https://doi.org/10.1109/CVPR.2018.00474
Soomro, K., Zamir, A. R., & Shah, M. (2012). UCF101: A dataset of 101 human actions classes from videos in the wild (arXiv:1212.0402). arXiv. https://doi.org/10.48550/arXiv.1212.0402
