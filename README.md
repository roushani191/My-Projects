# Smart Waste Segregation using CNN and Transfer Learning

Classifies waste images (cardboard, glass, metal, paper, plastic, trash) with a CNN
and transfer learning (MobileNetV2, ResNet50V2, EfficientNetB0), compared against a
baseline CNN trained from scratch. Includes a Streamlit demo, a webcam demo, TFLite
export, and an optional Raspberry Pi servo sorter.

## Project structure

```
smart-waste-segregation/
├── data/
│   ├── raw/dataset-resized/<class>/*.jpg   <- put the TrashNet dataset here
│   ├── processed/{train,val,test}/         <- created by split_data.py
│   └── custom_test/<class>/*.jpg           <- your own photos (10-15 per class)
├── src/
│   ├── config.py          all settings in one place
│   ├── explore_data.py    step 1: counts + charts
│   ├── split_data.py      step 2: 70/15/15 stratified split
│   ├── data_loader.py     datasets + class weights
│   ├── model.py           baseline CNN + transfer learning models
│   ├── train.py           step 3/4: training (2 phases for transfer learning)
│   ├── evaluate.py        step 5: report + confusion matrix
│   ├── compare_models.py  step 6: comparison table for the report
│   ├── export_tflite.py   step 7: TensorFlow Lite export
│   └── predict.py         single-image prediction
├── app/
│   ├── app.py             Streamlit demo
│   └── webcam_demo.py     live OpenCV demo
├── hardware/rpi_inference.py   optional Raspberry Pi + servo
├── models/    results/    report/
└── requirements.txt
```

## Setup (VS Code, Python 3.10 or 3.11)

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Run every command below from the project root.

## Run order

```bash
python src/explore_data.py                  # 1. dataset charts
python src/split_data.py                    # 2. train/val/test split

python src/train.py --model baseline        # 3. benchmark CNN from scratch
python src/train.py --model mobilenetv2     # 4. transfer learning
python src/train.py --model resnet50v2
python src/train.py --model efficientnetb0

python src/evaluate.py --model mobilenetv2                 # 5. test-set results
python src/evaluate.py --model mobilenetv2 --data custom   #    your own photos
python src/compare_models.py                               # 6. comparison table

python src/export_tflite.py --model mobilenetv2            # 7. TFLite

python src/predict.py path/to/image.jpg                    # quick prediction
streamlit run app/app.py                                   # demo app
python app/webcam_demo.py                                  # live webcam demo
```

On a CPU-only laptop, start with `baseline` and `mobilenetv2`. Add the heavier
models later, or train them on Google Colab and copy the `.keras` files into `models/`.

## Which output goes in which report chapter

| Report chapter | File(s) in results/ |
|---|---|
| Ch. 4 Dataset | class_distribution.png, sample_images.png, split_summary.csv |
| Ch. 4 Training strategy | <model>_curves.png |
| Ch. 6 Test results | <model>_test_report.txt, <model>_test_confusion.png |
| Ch. 6 Model comparison | model_comparison.csv, model_comparison.png |
| Ch. 6 Real-world test | <model>_custom_report.txt, <model>_custom_confusion.png |

## Known limitations (mention these in your report)

- TrashNet has several photos of the same object, so random splits can leak near-duplicates; the custom test set gives a more honest estimate.
- The "trash" class is small (about 5% of the data); class weights and augmentation are used to compensate.
- There is no "empty / background" class, so the system may guess when no item is shown. The confidence threshold reduces this; adding a background class is a good future improvement.
- Only one item per image; mixed waste in one frame is not handled (future work: object detection with YOLO).
