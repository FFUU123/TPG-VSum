# TPG-VSum: Temporal Prompting with Graph-Guided Keyframe Sampling for Video Summarization

TPG-VSum is a video summarization framework that combines **Temporal
Prompting (TP)** and **Graph-Guided Keyframe Sampling (GGKS)** to
estimate frame-level importance and generate concise video summaries.

## Overview

Video summarization aims to identify informative frames while preserving
the essential content of a video. TPG-VSum addresses this task through
two complementary components:

-   **Temporal Prompting (TP):** combines learnable temporal index
    embeddings and shared slot embeddings through attention-based
    weighted fusion. The fused temporal feature is projected and added
    to the original frame representation through a residual connection.
-   **Graph-Guided Keyframe Sampling (GGKS):** constructs a sparse graph
    over frame representations and applies graph-based relational
    reasoning with reliability-aware edge filtering to refine
    frame-level importance estimates.

## Method

### Temporal Prompting

For each frame, temporal prompting combines a learnable temporal index
embedding with shared slot embeddings. Attention-based fusion produces a
time-conditioned feature that is projected and added to the original
frame representation.

### Graph-Guided Keyframe Sampling

GGKS models relationships among sampled frames using a sparse temporal
graph. Candidate neighbors are selected within a local temporal window,
followed by nearest-neighbor selection and reliability-aware filtering.
GraphSAGE aggregates information from retained connections to produce
graph-enhanced frame representations and importance scores.

The center frame is included in its candidate neighbor set. Self-loops
are subject to the same selection and reliability filtering criteria as
other candidate edges. If a node has no retained neighbors, its
neighborhood aggregation vector is set to zero; the node can still be
updated through its self-transformation branch and learnable bias.

### Training and inference

During training, Top-K selection constructs a keyframe subset used by
the keyframe prediction objective. The discrete indices are
non-differentiable, while gradients can propagate through predictions
computed for the selected frames.

During inference, Top-K selection is applied under a predefined summary
budget. Selected frames are restored to their original temporal order to
form the final summary.

## Datasets and evaluation

  -----------------------------------------------------------------------
  Dataset                 Role                    Evaluation
  ----------------------- ----------------------- -----------------------
  SumMe                   Video summarization     Kendall's tau and
                          benchmark               Spearman's rho

  TVSum                   Video summarization     Kendall's tau and
                          benchmark               Spearman's rho

  VideoXum                Large-scale,            F1 score
                          open-domain video       
                          summarization benchmark 
  -----------------------------------------------------------------------

For SumMe and TVSum, ranking metrics are computed from continuous
frame-level importance scores before discrete Top-K summary
reconstruction. For VideoXum, predicted frame-level scores are converted
into a binary summary under the benchmark's summary budget and evaluated
against reference summaries.

### Data preparation

-   **SumMe and TVSum:** pre-extracted 1024-dimensional GoogLeNet pool5
    frame features are used. Sampling indices (`picks`) align
    sampled-frame predictions with the original video timeline.
-   **VideoXum:** pre-extracted 768-dimensional BLIP visual features are
    used. Adaptive average pooling is applied along the feature
    dimension to obtain 1024-dimensional representations while
    preserving temporal resolution.

The temporal prompt table uses a maximum sequence length of 4096 sampled
frame features. The maximum feature sequence lengths reported for SumMe,
TVSum, and VideoXum are 649, 1294, and 755, respectively.

## Experimental settings

The reported SumMe and TVSum experiments follow five-fold
cross-validation at the video level. Each fold uses 80% of the videos
for training and 20% for testing. No separate validation set is
constructed in the reported protocol; the best and last checkpoints are
compared on the corresponding test fold using mean Spearman's rho. This
checkpoint-selection procedure may introduce model-selection bias and
should be considered when interpreting the results.

The reported VideoXum split consists of 8,000 training videos, 2,001
validation videos, and 4,000 test videos. The validation set is used for
checkpoint selection, and the test set is reserved for final evaluation.

The main training configuration reported for SumMe and TVSum is:

  Setting                       Value
  ----------------- -----------------
  Optimizer                      Adam
  Training epochs                 100
  Learning rate                  1e-3
  Weight decay                   1e-7
  Batch size                        1
  Random seed                     123
  GPU                 NVIDIA RTX 3090

For VideoXum, the reported configuration uses Adam, 100 epochs, a
learning rate of 1e-3, weight decay of 1e-7, and a batch size of 1 per
GPU, with mixed-precision training. The checkpoint with the highest
validation F1 score is selected.

## Reported results

The following are the results reported in the manuscript. They are
reference values and may depend on the exact data splits, feature files,
preprocessing, and evaluation implementation.

  Dataset    Metric             TPG-VSum
  ---------- ---------------- ----------
  SumMe      Kendall's tau         0.382
  SumMe      Spearman's rho        0.493
  TVSum      Kendall's tau         0.228
  TVSum      Spearman's rho        0.297
  VideoXum   F1                     26.5

### Computational cost

The manuscript reports 22.846M parameters and 119.299G FLOPs for the
complete TPG-VSum model. On the reported hardware and measurement setup,
inference time is 69.531 ms and GPU memory consumption is 242.271 MB.
Graph construction on a 755-frame feature sequence, with temporal window
radius 30 and at most 15 retained neighbors per node, takes 13.92 ms and
uses approximately 15 MB of additional GPU memory.

These measurements should be interpreted in the context of the hardware,
input length, batch size, and profiling procedure used for the reported
experiments.

## Installation

The exact dependency versions and installation procedure should be
specified alongside the released implementation. A typical environment
requires:

-   Python
-   PyTorch
-   NumPy
-   SciPy
-   h5py or the data-format library used by the provided dataset files

Use the dependency versions and environment configuration supplied with
the released code. This README does not assume unverified package
versions or installation commands.

## Data preparation

Prepare the datasets and feature files according to their respective
official protocols. The implementation is expected to access, as
applicable:

-   frame-level feature sequences;
-   frame sampling indices (`picks`);
-   original video frame counts;
-   ground-truth importance annotations or reference summaries;
-   official train/validation/test partitions for VideoXum.

Dataset download links, directory layouts, preprocessing scripts, and
feature extraction instructions should be added when they are included
in the code release. Do not redistribute datasets or extracted features
unless their licenses permit it.

## Training and evaluation

Training and evaluation commands depend on the entry-point scripts and
configuration files in the released repository. Add the exact commands
after confirming the script names and argument conventions.

``` bash
# Train on SumMe
<SumMe training command>

# Train on TVSum
<TVSum training command>

# Train on VideoXum
<VideoXum training command>

# Evaluate a trained checkpoint
<evaluation command>
```

Replace the placeholders with commands tested against the released code.
The corresponding configuration files should document graph
hyperparameters, temporal prompting settings, loss weights, summary
budget, and checkpoint-selection protocol.

## Reproducibility notes

For reproducible comparisons, report:

1.  dataset version and split files;
2.  feature extraction backbone and feature dimensions;
3.  random seeds and cross-validation folds;
4.  graph construction hyperparameters;
5.  temporal prompting configuration;
6.  all loss definitions and loss weights;
7.  checkpoint-selection procedure;
8.  summary reconstruction and evaluation scripts;
9.  hardware and runtime measurement settings.

For SumMe and TVSum, note that selecting between checkpoints using the
test fold can introduce model-selection bias. A validation-based
checkpoint-selection protocol is preferable for new experiments.

## Limitations

TPG-VSum has several limitations. The temporal prompt table uses a
predefined maximum sequence length, so longer sampled sequences require
an extension or interpolation strategy. Local sparse graph construction
may not fully capture dependencies between temporally distant events. In
addition, visual-only representations may have difficulty distinguishing
visually similar events with different semantic importance.

## Citation

If you use TPG-VSum in your research, please cite the corresponding
paper. Replace the placeholder below with the final bibliographic
information when available.

``` bibtex
@article{tpgvsum,
  title   = {TPG-VSum: Temporal Prompting with Graph-Guided Keyframe Sampling for Video Summarization},
  author  = {Authors},
  journal = {Journal},
  year    = {Year}
}
```

## Acknowledgements

Add acknowledgements, funding information, and the software license
applicable to the released implementation.
