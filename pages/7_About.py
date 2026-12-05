"""Page 7: About DateSense AI."""

import streamlit as st

from components.header import render_page_header
from utils.constants import MODEL_SPEC


render_page_header(
    title="About DateSense AI",
    subtitle="Scientific background, ANN methodology, preprocessing integrity, and operational boundaries.",
    badge="Documentation & Methodology",
)

st.markdown(
    """
    <div class="ds-card">
        <div class="ds-section-title">1. Project Introduction</div>
        <p style="font-size:0.92rem;line-height:1.65;margin:0;">
            <strong>DateSense AI</strong> is an agricultural research and machine-learning web platform built to
            classify seven date fruit cultivars (<strong>BERHI</strong>, <strong>DEGLET</strong>, <strong>DOKOL</strong>,
            <strong>IRAQI</strong>, <strong>ROTANA</strong>, <strong>SAFAVI</strong>, and <strong>SOGAY</strong>)
            using an existing trained PyTorch Artificial Neural Network (ANN). It pairs deterministic preprocessing
            and validated inference with interactive exploratory analytics and transparent evaluation reporting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2, gap="medium")

with col1:
    st.markdown(
        """
        <div class="ds-card">
            <div class="ds-section-title">2. Research Motivation</div>
            <p style="font-size:0.89rem;line-height:1.6;margin:0;">
                Automated post-harvest cultivar identification supports quality grading, supply-chain traceability,
                and agronomic research. Rather than relying solely on subjective visual inspection, quantitative
                morphological, color-channel, and wavelet texture descriptors enable reproducible, high-throughput
                varietal classification across agricultural laboratories and sorting workflows.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="ds-card">
            <div class="ds-section-title">3. Dataset Overview</div>
            <p style="font-size:0.89rem;line-height:1.6;margin:0;">
                The application uses <code>DateFruit_Dataset.csv</code>, containing <strong>898 records</strong> across
                <strong>34 numerical features</strong> and <strong>7 target classes</strong> with zero missing or
                duplicate rows. Features span four measurement families: 12 shape and size descriptors, 4 shape
                factors, 12 RGB color statistics, and 6 entropy and Daubechies-4 wavelet texture descriptors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

col3, col4 = st.columns(2, gap="medium")

with col3:
    st.markdown(
        """
        <div class="ds-card">
            <div class="ds-section-title">4. ANN Methodology</div>
            <p style="font-size:0.89rem;line-height:1.6;margin:0;">
                The classifier was trained in PyTorch for <strong>100 epochs</strong> with a batch size of
                <strong>32</strong> using the <strong>Adam</strong> optimizer and <strong>CrossEntropyLoss</strong>.
                During inference, DateSense AI loads the preserved weights from <code>models/ann_model.pth</code>
                in <code>model.eval()</code> mode under <code>torch.inference_mode()</code>, converts raw logits into
                class probabilities via <code>Softmax(logits)</code>, and selects the predicted class using
                <code>argmax</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        """
        <div class="ds-card">
            <div class="ds-section-title">5. Feature Engineering & Preprocessing</div>
            <p style="font-size:0.89rem;line-height:1.6;margin:0;">
                Because standalone scaler artifacts were not exported separately from the notebook, DateSense AI
                deterministically reconstructs both <code>LabelEncoder</code> and <code>StandardScaler</code> from
                the original dataset using the exact <strong>80/20</strong> split with
                <code>random_state=42</code>. Crucially, <code>StandardScaler</code> is fit <em>only</em> on
                <code>X_train</code> (718 records) and never re-fit on incoming single or batch records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="ds-card">
        <div class="ds-section-title">6. Model Architecture & 7. Evaluation Methodology</div>
        <p style="font-size:0.9rem;line-height:1.65;margin-bottom:0.65rem;">
            <strong>Architecture:</strong> A three-layer feedforward multilayer perceptron:
            <code>Input (34) &rarr; Linear(64) &rarr; ReLU &rarr; Linear(64) &rarr; ReLU &rarr; Linear(7)</code>.
            Output neurons emit unnormalized logits corresponding to the alphabetically ordered
            <code>LabelEncoder</code> classes.
        </p>
        <p style="font-size:0.9rem;line-height:1.65;margin:0;">
            <strong>Evaluation Methodology:</strong> Performance is measured on the 180-record held-out test split
            (20% of 898 records, <code>random_state=42</code>), achieving
            <strong>{MODEL_SPEC['train_accuracy_pct']:.2f}%</strong> training accuracy and
            <strong>{MODEL_SPEC['test_accuracy_pct']:.2f}%</strong> testing accuracy, with a macro F1-score of
            <strong>0.93</strong> and a weighted F1-score of <strong>0.95</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ds-card-cream">
        <div class="ds-section-title">8. Important Limitations & Operational Scope</div>
        <ul style="font-size:0.89rem;line-height:1.65;margin:0;padding-left:1.25rem;">
            <li>
                <strong>Numerical Feature Input Only (Not an Image Classifier):</strong> This ANN analyzes 34
                pre-extracted numerical morphological, color, and wavelet measurements. It does <em>not</em>
                accept raw fruit photographs or operate as a Convolutional Neural Network (CNN).
            </li>
            <li>
                <strong>Closed-Set Seven-Cultivar Assumption:</strong> Predictions are constrained to the seven
                varieties present in the training dataset; unknown cultivars outside these seven classes will
                still be mapped to one of the seven labels.
            </li>
            <li>
                <strong>Distribution Shift Sensitivity:</strong> Because input features are standardized using the
                original training set mean and variance, measurements acquired under different imaging scales,
                lighting calibrations, or extraction pipelines may degrade accuracy.
            </li>
            <li>
                <strong>Confidence Interpretation:</strong> Softmax probabilities reflect model logit preference
                rather than calibrated ground-truth certainty. Per-class test performance also varies (for example,
                IRAQI precision is 0.71 and DEGLET recall is 0.80).
            </li>
            <li>
                <strong>Session-Scoped History:</strong> Prediction logs live solely in browser session state and
                are not written to a persistent external database.
            </li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ds-card">
        <div class="ds-section-title">9. Technology Stack</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:0.65rem;margin-top:0.5rem;">
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>Python</strong><br><span style="font-size:0.8rem;color:#7B857C;">Core runtime & architecture</span>
            </div>
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>Streamlit</strong><br><span style="font-size:0.8rem;color:#7B857C;">Interactive web application</span>
            </div>
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>PyTorch</strong><br><span style="font-size:0.8rem;color:#7B857C;">ANN definition & inference</span>
            </div>
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>Scikit-learn</strong><br><span style="font-size:0.8rem;color:#7B857C;">Scaling, encoding & metrics</span>
            </div>
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>Pandas &amp; NumPy</strong><br><span style="font-size:0.8rem;color:#7B857C;">Tabular processing & validation</span>
            </div>
            <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.7rem 0.85rem;">
                <strong>Plotly &amp; Matplotlib</strong><br><span style="font-size:0.8rem;color:#7B857C;">Research charts & visual assets</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
