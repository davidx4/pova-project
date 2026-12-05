#set page(paper: "a4", margin: (x: 18mm, y: 16mm))
#set text(font: "Helvetica Neue", size: 10pt)
#set par(justify: true)

#align(center)[
  #text(size: 16pt, weight: "bold")[Car License Plate Recognition]
  #h(1fr)
  #text(size: 8pt, fill: gray)[Project Proposal — POVa]
  #h(1fr)
  #text(size: 9pt)[David Machů, Sandro Montesu]
]

#v(4pt)
#line(length: 100%, stroke: 0.5pt)
#v(6pt)

= Project Task

The goal is to develop and evaluate a two-stage Automatic License Plate Recognition (ALPR) system consisting of license plate detection and optical character recognition (OCR). We will compare two object detection architectures *YOLO* and *RT-DETR* combined with a shared OCR model *TrOCR*.

#figure(
  image("images/pipeline.svg", width: 90%),
  caption: [Proposed ALPR pipelines using two detectors and a shared OCR model.],
)

= Proposed Approach

- *Detection:* Fine-tune YOLO and RT-DETR using *bounding box* annotations of license plates.
- *Recognition:* Fine-tune TrOCR using *cropped license plate images* and ground-truth *text labels*.
- *Integration:* Combine both detectors with TrOCR to create two complete ALPR pipelines.

*Team responsibilities:*
- *David Machů:* YOLO preprocessing, training and evaluation.
- *Sandro Montesu:* RT-DETR preprocessing, training and evaluation.
- *Both:* TrOCR preprocessing, training and evaluation. System integration and final comparison.

We will use Python, PyTorch, Ultralytics and Hugging Face Transformers. Our own implementation will cover dataset preparation, model adaptation, experiment execution, evaluation and pipeline integration.

= Dataset

We plan to use #link("https://github.com/raysonlaroca/rodosol-alpr-dataset")[*RodoSol-ALPR*], containing 20,000 vehicle images with annotated *license plate corners* and *text*. The annotations support both detection and OCR training. Access to the dataset is restricted to academic purposes and requires submitting an application for approval.

Alternatively, we may use the *dataset mentioned in the topic description*, which we have requested and are currently waiting to receive.

Other potential datasets include:

#table(
  columns: (0.9fr, 0.75fr, 1.8fr, 3fr),
  inset: 5pt,
  align: (left, center, left, left),

  table.header(
    [*Dataset*], [*Images*], [*Annotations*], [*Notes*],
  ),

  [#link("https://github.com/detectRecog/CCPD")[CCPD 2019]], [300,000+], [Bbox, corners, text],
  [Includes non-Latin (Chinese) characters],

  [#link("https://github.com/Emirismail/ELP")[ELP 1.0]], [4,744], [Bbox, corners, text],
  [European plates; access upon request],

  [#link("https://github.com/raysonlaroca/ufpr-alpr-dataset")[UFPR-ALPR]], [4,500], [Bbox, text, char. positions],
  [Only 150 vehicles; academic access required],
)

= Evaluation

#grid(
  columns: (1.3fr, 1fr),
  column-gutter: 12pt,

  [
    *Individual models:*
    - Detection: mAP\@0.5, mAP\@0.5:0.95, precision and recall.
    - OCR: exact-match accuracy and Character Error Rate (CER).

    *Complete ALPR pipelines:*
    - YOLO + TrOCR versus RT-DETR + TrOCR.
    - End-to-end recognition accuracy and error analysis.

    Validation data will be used for model selection. The test set will be reserved for final evaluation.
  ],

  [
    #image("images/models.svg", width: 100%)
    #align(center)[
    #text(size: 9pt)[
      Figure 2: Training and evaluation of individual models using shared dataset splits.
    ]
  ]
  ],
)
