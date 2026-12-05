"""Application constants, feature schemas, design tokens, and verified model metadata."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATE_PATHS = [
    BASE_DIR / "data" / "DateFruit_Dataset.csv",
    BASE_DIR / "DateFruit_Dataset.csv",
]
MODEL_PATH = BASE_DIR / "models" / "ann_model.pth"
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
TRAINING_LOSS_IMAGE_PATH = ASSETS_DIR / "ann_training_loss.png"
CONFUSION_MATRIX_IMAGE_PATH = ASSETS_DIR / "confusion_matrix.png"

APP_NAME = "DateSense AI"
APP_TAGLINE = "Intelligent Insights for Date Fruit Classification"

COLORS = {
    "forest_green": "#244C38",
    "deep_green": "#183829",
    "sage_green": "#789477",
    "soft_green": "#E6EDE3",
    "warm_cream": "#F4EFDF",
    "off_white": "#FAF9F4",
    "harvest_gold": "#B68B55",
    "dark_text": "#26342B",
    "muted_text": "#7B857C",
    "border_subtle": "#DCE3D8",
    "white": "#FFFFFF",
}

CLASS_CHART_PALETTE = [
    "#244C38",  # BERHI
    "#B68B55",  # DEGLET
    "#789477",  # DOKOL
    "#4A6B5D",  # IRAQI
    "#8E6C3E",  # ROTANA
    "#183829",  # SAFAVI
    "#A2B49E",  # SOGAY
]

CLASS_NAMES = [
    "BERHI",
    "DEGLET",
    "DOKOL",
    "IRAQI",
    "ROTANA",
    "SAFAVI",
    "SOGAY",
]

VARIETY_METADATA = {
    "BERHI": {
        "short_label": "Berhi",
        "accent": "#244C38",
        "code": "BRH",
        "note": "Distinct rounded silhouette with relatively low aspect ratio and high roundness.",
    },
    "DEGLET": {
        "short_label": "Deglet",
        "accent": "#B68B55",
        "code": "DGL",
        "note": "Medium-sized elongated cultivar; shares some morphological overlap with Dokol and Sogay.",
    },
    "DOKOL": {
        "short_label": "Dokol",
        "accent": "#789477",
        "code": "DKL",
        "note": "Most frequent variety in the dataset (204 samples), characterized by compact dimensions.",
    },
    "IRAQI": {
        "short_label": "Iraqi",
        "accent": "#4A6B5D",
        "code": "IRQ",
        "note": "Smaller cultivar subset (72 samples) with high recall (1.00) on the held-out test split.",
    },
    "ROTANA": {
        "short_label": "Rotana",
        "accent": "#8E6C3E",
        "code": "RTN",
        "note": "High-precision variety (1.00 precision) with distinctive area and color intensity profiles.",
    },
    "SAFAVI": {
        "short_label": "Safavi",
        "accent": "#183829",
        "code": "SFV",
        "note": "Dark-toned, large-area cultivar achieving 1.00 precision, recall, and F1-score in evaluation.",
    },
    "SOGAY": {
        "short_label": "Sogay",
        "accent": "#617D68",
        "code": "SGY",
        "note": "Balanced mid-to-large cultivar (94 samples) achieving 1.00 recall on the test set.",
    },
}

FEATURE_COLUMNS = [
    "AREA",
    "PERIMETER",
    "MAJOR_AXIS",
    "MINOR_AXIS",
    "ECCENTRICITY",
    "EQDIASQ",
    "SOLIDITY",
    "CONVEX_AREA",
    "EXTENT",
    "ASPECT_RATIO",
    "ROUNDNESS",
    "COMPACTNESS",
    "SHAPEFACTOR_1",
    "SHAPEFACTOR_2",
    "SHAPEFACTOR_3",
    "SHAPEFACTOR_4",
    "MeanRR",
    "MeanRG",
    "MeanRB",
    "StdDevRR",
    "StdDevRG",
    "StdDevRB",
    "SkewRR",
    "SkewRG",
    "SkewRB",
    "KurtosisRR",
    "KurtosisRG",
    "KurtosisRB",
    "EntropyRR",
    "EntropyRG",
    "EntropyRB",
    "ALLdaub4RR",
    "ALLdaub4RG",
    "ALLdaub4RB",
]

TARGET_COLUMN = "Class"

FEATURE_GROUPS = {
    "Shape and Size Features": [
        "AREA",
        "PERIMETER",
        "MAJOR_AXIS",
        "MINOR_AXIS",
        "ECCENTRICITY",
        "EQDIASQ",
        "SOLIDITY",
        "CONVEX_AREA",
        "EXTENT",
        "ASPECT_RATIO",
        "ROUNDNESS",
        "COMPACTNESS",
    ],
    "Shape Factor Features": [
        "SHAPEFACTOR_1",
        "SHAPEFACTOR_2",
        "SHAPEFACTOR_3",
        "SHAPEFACTOR_4",
    ],
    "Color Statistics": [
        "MeanRR",
        "MeanRG",
        "MeanRB",
        "StdDevRR",
        "StdDevRG",
        "StdDevRB",
        "SkewRR",
        "SkewRG",
        "SkewRB",
        "KurtosisRR",
        "KurtosisRG",
        "KurtosisRB",
    ],
    "Texture and Wavelet Features": [
        "EntropyRR",
        "EntropyRG",
        "EntropyRB",
        "ALLdaub4RR",
        "ALLdaub4RG",
        "ALLdaub4RB",
    ],
}

FEATURE_DESCRIPTIONS = {
    "AREA": "Total pixel area enclosed by the segmented date fruit region.",
    "PERIMETER": "Boundary contour length of the fruit region in pixels.",
    "MAJOR_AXIS": "Length of the primary (longest) axis of the fitted ellipse.",
    "MINOR_AXIS": "Length of the secondary (shortest) axis of the fitted ellipse.",
    "ECCENTRICITY": "Elongation index from 0 (circle) toward 1 (line segment).",
    "EQDIASQ": "Diameter of a circle with an area equal to the fruit region.",
    "SOLIDITY": "Ratio of fruit area to its convex hull area.",
    "CONVEX_AREA": "Pixel area of the smallest convex polygon enclosing the fruit.",
    "EXTENT": "Ratio of fruit area to the area of its bounding box.",
    "ASPECT_RATIO": "Ratio of major axis length to minor axis length.",
    "ROUNDNESS": "Circularity measure derived from area and perimeter.",
    "COMPACTNESS": "Ratio comparing equivalent diameter to major axis length.",
    "SHAPEFACTOR_1": "Normalized morphological ratio (major axis / area).",
    "SHAPEFACTOR_2": "Normalized morphological ratio (minor axis / area).",
    "SHAPEFACTOR_3": "Normalized area-to-major-axis-squared shape factor.",
    "SHAPEFACTOR_4": "Normalized area-to-axis-product shape factor.",
    "MeanRR": "Mean intensity in the red (R) color channel.",
    "MeanRG": "Mean intensity in the green (G) color channel.",
    "MeanRB": "Mean intensity in the blue (B) color channel.",
    "StdDevRR": "Standard deviation of intensity in the red (R) channel.",
    "StdDevRG": "Standard deviation of intensity in the green (G) channel.",
    "StdDevRB": "Standard deviation of intensity in the blue (B) channel.",
    "SkewRR": "Skewness of pixel intensity distribution in the red (R) channel.",
    "SkewRG": "Skewness of pixel intensity distribution in the green (G) channel.",
    "SkewRB": "Skewness of pixel intensity distribution in the blue (B) channel.",
    "KurtosisRR": "Kurtosis of pixel intensity distribution in the red (R) channel.",
    "KurtosisRG": "Kurtosis of pixel intensity distribution in the green (G) channel.",
    "KurtosisRB": "Kurtosis of pixel intensity distribution in the blue (B) channel.",
    "EntropyRR": "Texture entropy energy in the red (R) channel.",
    "EntropyRG": "Texture entropy energy in the green (G) channel.",
    "EntropyRB": "Texture entropy energy in the blue (B) channel.",
    "ALLdaub4RR": "Daubechies-4 wavelet transform feature in the red (R) channel.",
    "ALLdaub4RG": "Daubechies-4 wavelet transform feature in the green (G) channel.",
    "ALLdaub4RB": "Daubechies-4 wavelet transform feature in the blue (B) channel.",
}

# Verified experimental configuration & results from ANN_classifier.ipynb
MODEL_SPEC = {
    "model_name": "Artificial Neural Network Classifier (ANNC)",
    "framework": "PyTorch",
    "input_features": 34,
    "hidden_layer_1": 64,
    "hidden_layer_2": 64,
    "output_classes": 7,
    "activation": "ReLU",
    "optimizer": "Adam",
    "loss_function": "CrossEntropyLoss",
    "epochs": 100,
    "batch_size": 32,
    "test_size": 0.2,
    "random_state": 42,
    "train_samples": 718,
    "test_samples": 180,
    "train_accuracy": 0.9944289693593314,
    "test_accuracy": 0.9444444444444444,
    "train_accuracy_pct": 99.44,
    "test_accuracy_pct": 94.44,
}

# Exact epoch-by-epoch training loss recorded during training in ANN_classifier.ipynb
TRAINING_LOSS_HISTORY = [
    1.5993716474363067, 0.9845925811937593, 0.6603827909838854, 0.5063903024601737,
    0.41643946213144445, 0.36553023601972956, 0.3177900688727918, 0.2888314938976904,
    0.2690710600538174, 0.2467094141377712, 0.22843653893404353, 0.22511451693464454,
    0.2133544729114575, 0.2009604920666862, 0.19226173164120625, 0.1828270300828481,
    0.18287160108514483, 0.17180571441530848, 0.16833885141692453, 0.1620857091335201,
    0.15958846206867594, 0.15618364205765525, 0.1518850398138373, 0.14498848560419256,
    0.14038005572922715, 0.13690927846767112, 0.13572316062649645, 0.13569395013755411,
    0.12361918373194246, 0.11807529433191985, 0.12193638405926048, 0.1144221397454028,
    0.11299386864377596, 0.11365606658638022, 0.106718020601857, 0.10520120158085916,
    0.10533375805632982, 0.10187551156101453, 0.09867884686688859, 0.09796388434832475,
    0.09830147631902217, 0.10076506749252091, 0.09034670050927855, 0.08821556297932495,
    0.09019822718622293, 0.08730114787858509, 0.08779884364279532, 0.0855262914988988,
    0.08149323608300812, 0.07965850344441396, 0.07740675721805242, 0.07776801225866779,
    0.08094043742273843, 0.07666656404505368, 0.07282035358374664, 0.06921849416408034,
    0.0673841278491578, 0.06686568800826923, 0.06789575201721244, 0.06853348429737649,
    0.0691535816758788, 0.06587698295826616, 0.06094972957392589, 0.06611838861054697,
    0.06310067046693109, 0.061532765730675884, 0.056698567802112416, 0.054207152793375894,
    0.06496429959088978, 0.06946304154097203, 0.05386446488497151, 0.05396952651814664,
    0.05203864541849054, 0.04972970926703517, 0.050837312215384005, 0.049310187866241986,
    0.04984045349071866, 0.04600972122665816, 0.04439221013825086, 0.04703260298226869,
    0.04138938103566429, 0.04594583552029804, 0.04132356699089154, 0.04219350586113491,
    0.058898437674829225, 0.05994702819514303, 0.061263870629469, 0.0450279724195309,
    0.036940298517932464, 0.03617482154544516, 0.03702576244690956, 0.03543465659748711,
    0.03390682446134788, 0.030985320774283166, 0.03129539298396921, 0.030421652890804087,
    0.028818790429896962, 0.028605081888128457, 0.03195625655664375, 0.030954394769701785,
]
