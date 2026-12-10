import sys
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models, transforms
from skimage import transform

import streamlit as st
from streamlit_drawable_canvas import st_canvas


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Shape-Aware Breast Ultrasound Classification",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1450px;
        padding-top: 1.2rem;
        padding-bottom: 2.4rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(120,120,120,0.24);
        border-radius: 12px;
        padding: 10px 14px;
    }
    .pipeline-box {
        border: 1px solid rgba(120,120,120,0.24);
        border-radius: 12px;
        padding: 14px 16px;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path("/home/sjainab/Project AAI/BUSI")
MODELS_DIR = PROJECT_DIR / "models"
MEDSAM_REPO = PROJECT_DIR / "MedSAM"

MEDSAM_CKPT = MODELS_DIR / "medsam_vit_b.pth"

DEPLOYMENT_CKPT = (
    MODELS_DIR /
    "breast_ultrasound_medsam_shape10_deployment.pth"
)

if str(MEDSAM_REPO) not in sys.path:
    sys.path.insert(0, str(MEDSAM_REPO))

from segment_anything import sam_model_registry


# ============================================================
# DEVICE / TRANSFORM
# ============================================================

DEVICE = torch.device(
    "cuda:1"
    if torch.cuda.is_available()
    else "cpu"
)

classifier_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# MODELS
# ============================================================

@st.cache_resource(show_spinner=False)
def load_models():

    if not MEDSAM_CKPT.exists():
        raise FileNotFoundError(
            f"MedSAM checkpoint not found: {MEDSAM_CKPT}"
        )

    if not DEPLOYMENT_CKPT.exists():
        raise FileNotFoundError(
            f"Shape deployment checkpoint not found: {DEPLOYMENT_CKPT}"
        )

    medsam = sam_model_registry["vit_b"](
        checkpoint=str(MEDSAM_CKPT)
    ).to(DEVICE)

    medsam.eval()

    checkpoint = torch.load(
        DEPLOYMENT_CKPT,
        map_location=DEVICE,
        weights_only=False,
    )

    classifier = models.efficientnet_b0(
        weights=None
    )

    in_features = classifier.classifier[1].in_features

    classifier.classifier[1] = nn.Linear(
        in_features,
        1,
    )

    classifier.load_state_dict(
        checkpoint["model_state_dict"]
    )

    classifier = classifier.to(DEVICE)
    classifier.eval()

    return medsam, classifier, checkpoint


# ============================================================
# MEDSAM
# ============================================================

@torch.no_grad()
def prepare_medsam_embedding(
    medsam_model,
    image_gray,
):

    image_rgb = np.repeat(
        image_gray[:, :, None],
        3,
        axis=2,
    )

    H, W, _ = image_rgb.shape

    img_1024 = transform.resize(
        image_rgb,
        (1024, 1024),
        order=3,
        preserve_range=True,
        anti_aliasing=True,
    ).astype(np.float32)

    lo = float(img_1024.min())
    hi = float(img_1024.max())

    img_1024 = (
        (img_1024 - lo)
        /
        max(hi - lo, 1e-8)
    )

    img_tensor = (
        torch.from_numpy(img_1024)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(
            DEVICE,
            dtype=torch.float32,
        )
    )

    embedding = (
        medsam_model.image_encoder(
            img_tensor
        )
    )

    return embedding, H, W


@torch.no_grad()
def medsam_from_embedding(
    medsam_model,
    embedding,
    H,
    W,
    bbox,
):

    box_1024 = (
        bbox
        /
        np.array(
            [W, H, W, H],
            dtype=np.float32,
        )
        *
        1024.0
    )

    box_torch = torch.as_tensor(
        box_1024,
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(
        1,
        1,
        4,
    )

    sparse_embeddings, dense_embeddings = (
        medsam_model.prompt_encoder(
            points=None,
            boxes=box_torch,
            masks=None,
        )
    )

    low_res_logits, _ = (
        medsam_model.mask_decoder(
            image_embeddings=embedding,
            image_pe=(
                medsam_model
                .prompt_encoder
                .get_dense_pe()
            ),
            sparse_prompt_embeddings=(
                sparse_embeddings
            ),
            dense_prompt_embeddings=(
                dense_embeddings
            ),
            multimask_output=False,
        )
    )

    pred = torch.sigmoid(
        low_res_logits
    )

    pred = F.interpolate(
        pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )

    pred = (
        pred
        .squeeze()
        .detach()
        .cpu()
        .numpy()
    )

    return (
        pred > 0.5
    ).astype(np.uint8)


# ============================================================
# PROMPT STABILITY
# ============================================================

def clip_box(
    box,
    W,
    H,
):

    x1, y1, x2, y2 = (
        np.asarray(
            box,
            dtype=np.float32,
        )
    )

    x1 = np.clip(
        x1,
        0,
        W - 2,
    )

    y1 = np.clip(
        y1,
        0,
        H - 2,
    )

    x2 = np.clip(
        x2,
        x1 + 1,
        W - 1,
    )

    y2 = np.clip(
        y2,
        y1 + 1,
        H - 1,
    )

    return np.array(
        [
            x1,
            y1,
            x2,
            y2,
        ],
        dtype=np.float32,
    )


def scale_box(
    box,
    factor,
    W,
    H,
):

    x1, y1, x2, y2 = (
        np.asarray(
            box,
            dtype=np.float32,
        )
    )

    cx = (
        x1 + x2
    ) / 2.0

    cy = (
        y1 + y2
    ) / 2.0

    bw = (
        x2 - x1
    ) * factor

    bh = (
        y2 - y1
    ) * factor

    new_box = np.array(
        [
            cx - bw / 2.0,
            cy - bh / 2.0,
            cx + bw / 2.0,
            cy + bh / 2.0,
        ],
        dtype=np.float32,
    )

    return clip_box(
        new_box,
        W,
        H,
    )


def shift_box(
    box,
    shift_x_fraction,
    shift_y_fraction,
    W,
    H,
):

    x1, y1, x2, y2 = (
        np.asarray(
            box,
            dtype=np.float32,
        )
    )

    bw = (
        x2 - x1
    )

    bh = (
        y2 - y1
    )

    dx = (
        shift_x_fraction
        *
        bw
    )

    dy = (
        shift_y_fraction
        *
        bh
    )

    shifted = np.array(
        [
            x1 + dx,
            y1 + dy,
            x2 + dx,
            y2 + dy,
        ],
        dtype=np.float32,
    )

    return clip_box(
        shifted,
        W,
        H,
    )


def make_prompt_variants(
    user_box,
    W,
    H,
):

    # Mild perturbations only.
    # The original box remains one of the candidates.
    variants = [
        user_box,
        scale_box(
            user_box,
            0.95,
            W,
            H,
        ),
        scale_box(
            user_box,
            1.05,
            W,
            H,
        ),
        shift_box(
            user_box,
            -0.03,
            0.0,
            W,
            H,
        ),
        shift_box(
            user_box,
            0.03,
            0.0,
            W,
            H,
        ),
    ]

    return variants


def dice_score(
    a,
    b,
):

    a = (
        a > 0
    ).astype(np.uint8)

    b = (
        b > 0
    ).astype(np.uint8)

    denom = (
        a.sum()
        +
        b.sum()
    )

    if denom == 0:
        return 1.0

    intersection = np.logical_and(
        a,
        b,
    ).sum()

    return float(
        2.0
        *
        intersection
        /
        denom
    )


def choose_medoid_mask(
    masks,
):

    n = len(
        masks
    )

    if n == 1:
        return 0, 1.0, np.ones(
            (1, 1),
            dtype=np.float32,
        )

    dice_matrix = np.zeros(
        (n, n),
        dtype=np.float32,
    )

    for i in range(n):

        for j in range(n):

            dice_matrix[
                i,
                j
            ] = dice_score(
                masks[i],
                masks[j],
            )

    mean_agreement = (
        dice_matrix.mean(
            axis=1
        )
    )

    medoid_idx = int(
        np.argmax(
            mean_agreement
        )
    )

    stability = float(
        mean_agreement[
            medoid_idx
        ]
    )

    return (
        medoid_idx,
        stability,
        dice_matrix,
    )


# ============================================================
# SHAPE CONTEXT
# ============================================================

def mask_to_bbox(
    mask
):

    ys, xs = np.where(
        mask > 0
    )

    if len(xs) == 0:
        raise ValueError(
            "The segmentation mask is empty."
        )

    return np.array(
        [
            xs.min(),
            ys.min(),
            xs.max(),
            ys.max(),
        ],
        dtype=np.float32,
    )


def dilate_lesion_mask(
    lesion_mask,
    margin,
):

    lesion_mask = (
        lesion_mask > 0
    ).astype(np.uint8)

    bbox = mask_to_bbox(
        lesion_mask
    )

    x1, y1, x2, y2 = (
        bbox.astype(int)
    )

    bbox_w = (
        x2 - x1 + 1
    )

    bbox_h = (
        y2 - y1 + 1
    )

    radius_x = max(
        1,
        int(
            round(
                bbox_w
                *
                margin
            )
        ),
    )

    radius_y = max(
        1,
        int(
            round(
                bbox_h
                *
                margin
            )
        ),
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            2 * radius_x + 1,
            2 * radius_y + 1,
        ),
    )

    dilated = cv2.dilate(
        lesion_mask,
        kernel,
        iterations=1,
    )

    return (
        dilated > 0
    ).astype(np.uint8), radius_x, radius_y


def make_shape_context(
    image_gray,
    lesion_mask,
    margin,
):

    (
        context_mask,
        radius_x,
        radius_y,
    ) = dilate_lesion_mask(
        lesion_mask,
        margin,
    )

    masked_image = np.zeros_like(
        image_gray
    )

    masked_image[
        context_mask > 0
    ] = image_gray[
        context_mask > 0
    ]

    bbox = mask_to_bbox(
        context_mask
    )

    x1, y1, x2, y2 = (
        bbox.astype(int)
    )

    roi = masked_image[
        y1:y2 + 1,
        x1:x2 + 1,
    ]

    if roi.size == 0:
        raise ValueError(
            "The shape-context ROI is empty."
        )

    return (
        roi,
        context_mask,
        (
            x1,
            y1,
            x2,
            y2,
        ),
        radius_x,
        radius_y,
    )


# ============================================================
# CLASSIFICATION
# ============================================================

@torch.no_grad()
def classify_roi(
    classifier,
    roi,
):

    roi_pil = (
        Image.fromarray(
            roi
        )
        .convert("RGB")
    )

    tensor = (
        classifier_transform(
            roi_pil
        )
        .unsqueeze(0)
        .to(DEVICE)
    )

    logit = (
        classifier(
            tensor
        )
        .squeeze()
    )

    return float(
        torch.sigmoid(
            logit
        ).item()
    )


# ============================================================
# VISUALIZATION
# ============================================================

def create_overlay(
    image_gray,
    user_box,
    lesion_mask,
    context_mask,
):

    out = cv2.cvtColor(
        image_gray,
        cv2.COLOR_GRAY2RGB,
    )

    # Green: user's prompt
    x1, y1, x2, y2 = (
        np.asarray(
            user_box
        ).astype(int)
    )

    cv2.rectangle(
        out,
        (x1, y1),
        (x2, y2),
        (40, 220, 90),
        2,
    )

    # Red: selected stable MedSAM contour
    lesion_contours, _ = (
        cv2.findContours(
            lesion_mask.astype(
                np.uint8
            ),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
    )

    cv2.drawContours(
        out,
        lesion_contours,
        -1,
        (255, 70, 70),
        2,
    )

    # Blue: 10% shape-context contour
    context_contours, _ = (
        cv2.findContours(
            context_mask.astype(
                np.uint8
            ),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
    )

    cv2.drawContours(
        out,
        context_contours,
        -1,
        (60, 170, 255),
        2,
    )

    return out


def create_segmentation_overlay(
    image_gray,
    mask,
):

    rgb = cv2.cvtColor(
        image_gray,
        cv2.COLOR_GRAY2RGB,
    ).astype(
        np.float32
    )

    colored = rgb.copy()

    colored[
        mask > 0,
        0
    ] = 255

    colored[
        mask > 0,
        1
    ] *= 0.35

    colored[
        mask > 0,
        2
    ] *= 0.35

    return np.clip(
        0.70 * rgb
        +
        0.30 * colored,
        0,
        255,
    ).astype(
        np.uint8
    )


def file_hash(
    data
):

    return hashlib.sha1(
        data
    ).hexdigest()


def bbox_signature(
    bbox
):

    return tuple(
        int(
            round(
                float(v)
            )
        )
        for v in bbox
    )


# ============================================================
# STATE
# ============================================================

defaults = {
    "current_file_hash":
        None,

    "embedding_file_hash":
        None,

    "embedding":
        None,

    "embedding_H":
        None,

    "embedding_W":
        None,

    "analysis_result":
        None,

    "analyzed_bbox":
        None,

    "canvas_version":
        0,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[
            key
        ] = value


# ============================================================
# HEADER
# ============================================================

st.title(
    "Shape-Aware Breast Ultrasound Classification"
)

st.caption(
    "MedSAM • stable prompt selection • "
    "validated 10% segmentation-shaped context • "
    "EfficientNet-B0 • uncertainty-aware referral"
)

st.warning(
    "Research prototype only — not intended for clinical diagnosis."
)


# ============================================================
# LOAD MODELS / PARAMETERS
# ============================================================

try:

    with st.spinner(
        "Loading MedSAM and shape-context classifier..."
    ):

        (
            medsam_model,
            classifier_model,
            config,
        ) = load_models()

except Exception as e:

    st.error(
        f"Model loading failed:\n\n{e}"
    )

    st.stop()


CLASSIFICATION_THRESHOLD = float(
    config[
        "classification_threshold"
    ]
)

RELIABILITY_CUTOFF = float(
    config[
        "reliability_cutoff"
    ]
)

SHAPE_MARGIN = float(
    config[
        "shape_margin"
    ]
)

# Additional UI safeguard only:
# prompt instability triggers review rather than altering the
# validated classification threshold.
PROMPT_STABILITY_MIN = 0.90


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "Final model"
    )

    st.write(
        "**Segmentation:** MedSAM ViT-B"
    )

    st.write(
        "**Classifier:** EfficientNet-B0"
    )

    st.metric(
        "Shape context",
        f"{SHAPE_MARGIN*100:.0f}%",
    )

    st.metric(
        "Decision threshold",
        f"{CLASSIFICATION_THRESHOLD:.3f}",
    )

    st.metric(
        "Reliability cutoff",
        f"{RELIABILITY_CUTOFF:.3f}",
    )

    st.divider()

    st.write(
        "**Prompt stability safeguard:** enabled"
    )

    st.caption(
        "The app evaluates several very small perturbations "
        "of the user box and selects the most stable MedSAM mask. "
        "It does not change the trained classifier threshold."
    )


# ============================================================
# UPLOAD
# ============================================================

st.header(
    "1. Upload ultrasound"
)

uploaded_file = st.file_uploader(
    "Choose one breast ultrasound image",
    type=[
        "png",
        "jpg",
        "jpeg",
    ],
)

if uploaded_file is None:

    st.info(
        "Upload an ultrasound image to begin."
    )

    st.stop()


uploaded_bytes = (
    uploaded_file.getvalue()
)

img_hash = file_hash(
    uploaded_bytes
)


if (
    st.session_state.current_file_hash
    != img_hash
):

    st.session_state.current_file_hash = (
        img_hash
    )

    st.session_state.embedding_file_hash = (
        None
    )

    st.session_state.embedding = (
        None
    )

    st.session_state.embedding_H = (
        None
    )

    st.session_state.embedding_W = (
        None
    )

    st.session_state.analysis_result = (
        None
    )

    st.session_state.analyzed_bbox = (
        None
    )

    st.session_state.canvas_version += 1


image_pil = (
    Image.open(
        uploaded_file
    )
    .convert("L")
)

image_gray = np.array(
    image_pil,
    dtype=np.uint8,
)

H, W = (
    image_gray.shape
)


# ============================================================
# DRAW BOX
# ============================================================

st.header(
    "2. Draw a tight lesion box"
)

st.write(
    "Draw **one reasonably tight box** around the lesion. "
    "You do not need to trace the lesion boundary."
)

st.caption(
    "Because the shape-based classifier is sensitive to lesion "
    "boundary geometry, the app checks several small perturbations "
    "of this box and selects the most stable MedSAM segmentation."
)


reset_col, _ = st.columns(
    [
        1.2,
        4.8,
    ]
)

with reset_col:

    if st.button(
        "Reset lesion box",
        use_container_width=True,
    ):

        st.session_state.analysis_result = (
            None
        )

        st.session_state.analyzed_bbox = (
            None
        )

        st.session_state.canvas_version += 1

        st.rerun()


MAX_CANVAS_WIDTH = 850

display_scale = min(
    1.0,
    MAX_CANVAS_WIDTH
    /
    float(W),
)

canvas_width = max(
    300,
    int(
        round(
            W
            *
            display_scale
        )
    ),
)

canvas_height = max(
    250,
    int(
        round(
            H
            *
            display_scale
        )
    ),
)


canvas_col, info_col = st.columns(
    [
        3.2,
        1.0,
    ],
    gap="large",
)


with canvas_col:

    canvas_result = st_canvas(
        background_image=(
            image_pil.convert(
                "RGB"
            )
        ),
        background_image_fit="contain",
        drawing_mode="labeled_rect",
        label="Lesion",
        stroke_width=3,
        stroke_color="#22C55E",
        fill_color="rgba(34,197,94,0.08)",
        width=canvas_width,
        height=canvas_height,
        max_display_height=720,
        initial_drawing=None,
        update_streamlit=True,
        return_image_data=False,
        key=(
            f"lesion_canvas_"
            f"{img_hash}_"
            f"{st.session_state.canvas_version}"
        ),
    )


boxes = (
    canvas_result.boxes_in_image_space
    if canvas_result is not None
    else None
)

bbox = None
valid_box = False


with info_col:

    st.subheader(
        "Selection"
    )

    st.write(
        f"Image: **{W} × {H} px**"
    )

    if not boxes:

        st.warning(
            "Draw one lesion box."
        )

    elif len(
        boxes
    ) > 1:

        st.error(
            "Keep exactly one lesion box."
        )

    else:

        box = boxes[0]

        x1 = int(
            round(
                box[
                    "left"
                ]
            )
        )

        y1 = int(
            round(
                box[
                    "top"
                ]
            )
        )

        x2 = int(
            round(
                box[
                    "left"
                ]
                +
                box[
                    "width"
                ]
            )
        )

        y2 = int(
            round(
                box[
                    "top"
                ]
                +
                box[
                    "height"
                ]
            )
        )

        x1 = max(
            0,
            min(
                x1,
                W - 2,
            ),
        )

        y1 = max(
            0,
            min(
                y1,
                H - 2,
            ),
        )

        x2 = max(
            x1 + 1,
            min(
                x2,
                W - 1,
            ),
        )

        y2 = max(
            y1 + 1,
            min(
                y2,
                H - 1,
            ),
        )

        bbox = np.array(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            dtype=np.float32,
        )

        valid_box = (
            (x2 - x1) >= 5
            and
            (y2 - y1) >= 5
        )

        st.write(
            f"**Box:** "
            f"{x2-x1} × "
            f"{y2-y1} px"
        )

        if valid_box:

            st.success(
                "Prompt ready"
            )

        else:

            st.error(
                "Box is too small."
            )


bbox_sig = (
    bbox_signature(
        bbox
    )
    if valid_box
    else None
)


result_is_stale = (
    st.session_state.analysis_result
    is not None
    and
    bbox_sig
    !=
    st.session_state.analyzed_bbox
)


if result_is_stale:

    st.info(
        "The lesion box changed. Run analysis again."
    )


# ============================================================
# ANALYSIS
# ============================================================

st.header(
    "3. Run shape-aware analysis"
)

run_col, clear_col, _ = st.columns(
    [
        1.4,
        1.2,
        4.0,
    ]
)

with run_col:

    run_clicked = st.button(
        "▶ Run analysis",
        type="primary",
        disabled=(
            not valid_box
            or
            (
                boxes is not None
                and
                len(
                    boxes
                )
                !=
                1
            )
        ),
        use_container_width=True,
    )


with clear_col:

    if st.button(
        "Clear result",
        use_container_width=True,
    ):

        st.session_state.analysis_result = (
            None
        )

        st.session_state.analyzed_bbox = (
            None
        )

        st.rerun()


if run_clicked:

    try:

        if (
            st.session_state.embedding_file_hash
            !=
            img_hash
            or
            st.session_state.embedding
            is
            None
        ):

            with st.spinner(
                "Encoding ultrasound with MedSAM..."
            ):

                (
                    embedding,
                    emb_H,
                    emb_W,
                ) = prepare_medsam_embedding(
                    medsam_model,
                    image_gray,
                )

                st.session_state.embedding = (
                    embedding
                )

                st.session_state.embedding_H = (
                    emb_H
                )

                st.session_state.embedding_W = (
                    emb_W
                )

                st.session_state.embedding_file_hash = (
                    img_hash
                )


        with st.spinner(
            "Checking prompt stability, selecting the stable "
            "MedSAM contour, and classifying the 10% shape ROI..."
        ):

            prompt_boxes = (
                make_prompt_variants(
                    bbox,
                    W,
                    H,
                )
            )

            masks = []
            variant_scores = []
            valid_boxes = []


            for candidate_box in prompt_boxes:

                candidate_mask = (
                    medsam_from_embedding(
                        medsam_model,
                        st.session_state.embedding,
                        st.session_state.embedding_H,
                        st.session_state.embedding_W,
                        candidate_box,
                    )
                )

                if int(
                    candidate_mask.sum()
                ) == 0:

                    continue

                (
                    candidate_roi,
                    candidate_context_mask,
                    candidate_context_bbox,
                    candidate_rx,
                    candidate_ry,
                ) = make_shape_context(
                    image_gray,
                    candidate_mask,
                    SHAPE_MARGIN,
                )

                candidate_score = (
                    classify_roi(
                        classifier_model,
                        candidate_roi,
                    )
                )

                masks.append(
                    candidate_mask
                )

                variant_scores.append(
                    candidate_score
                )

                valid_boxes.append(
                    candidate_box
                )


            if len(
                masks
            ) == 0:

                raise ValueError(
                    "MedSAM returned no usable segmentation. "
                    "Please redraw a tighter lesion box."
                )


            (
                medoid_idx,
                prompt_stability,
                dice_matrix,
            ) = choose_medoid_mask(
                masks
            )


            selected_mask = (
                masks[
                    medoid_idx
                ]
            )

            selected_prompt = (
                valid_boxes[
                    medoid_idx
                ]
            )

            (
                final_roi,
                final_context_mask,
                final_context_bbox,
                final_rx,
                final_ry,
            ) = make_shape_context(
                image_gray,
                selected_mask,
                SHAPE_MARGIN,
            )


            final_score = (
                classify_roi(
                    classifier_model,
                    final_roi,
                )
            )


            prediction = (
                "Malignant"
                if final_score
                >=
                CLASSIFICATION_THRESHOLD
                else
                "Benign"
            )


            decision_distance = abs(
                final_score
                -
                CLASSIFICATION_THRESHOLD
            )

            score_uncertain = (
                decision_distance
                <
                RELIABILITY_CUTOFF
            )

            prompt_unstable = (
                prompt_stability
                <
                PROMPT_STABILITY_MIN
            )

            needs_review = (
                score_uncertain
                or
                prompt_unstable
            )


            overlay = (
                create_overlay(
                    image_gray,
                    bbox,
                    selected_mask,
                    final_context_mask,
                )
            )

            segmentation_overlay = (
                create_segmentation_overlay(
                    image_gray,
                    selected_mask,
                )
            )


            st.session_state.analysis_result = {
                "selected_mask":
                    selected_mask,

                "selected_prompt":
                    selected_prompt,

                "context_mask":
                    final_context_mask,

                "context_bbox":
                    final_context_bbox,

                "shape_roi":
                    final_roi,

                "radius_x":
                    final_rx,

                "radius_y":
                    final_ry,

                "score":
                    final_score,

                "prediction":
                    prediction,

                "decision_distance":
                    decision_distance,

                "score_uncertain":
                    score_uncertain,

                "prompt_stability":
                    prompt_stability,

                "prompt_unstable":
                    prompt_unstable,

                "needs_review":
                    needs_review,

                "variant_scores":
                    variant_scores,

                "overlay":
                    overlay,

                "segmentation_overlay":
                    segmentation_overlay,
            }


            st.session_state.analyzed_bbox = (
                bbox_sig
            )

            result_is_stale = False


    except Exception as e:

        st.error(
            f"Analysis failed: {e}"
        )


# ============================================================
# RESULTS
# ============================================================

result = (
    st.session_state.analysis_result
)


if (
    result is not None
    and
    not result_is_stale
):

    st.header(
        "4. Results"
    )

    score = float(
        result[
            "score"
        ]
    )

    prediction = (
        result[
            "prediction"
        ]
    )

    needs_review = bool(
        result[
            "needs_review"
        ]
    )

    prompt_stability = float(
        result[
            "prompt_stability"
        ]
    )


    m1, m2, m3, m4 = st.columns(
        4
    )

    with m1:

        st.metric(
            "Prediction",
            prediction,
        )

    with m2:

        st.metric(
            "Malignancy model score",
            f"{score:.3f}",
        )

    with m3:

        st.metric(
            "Shape context",
            f"{SHAPE_MARGIN*100:.0f}%",
        )

    with m4:

        st.metric(
            "Reliability",
            (
                "Review"
                if needs_review
                else
                "Accepted"
            ),
        )


    st.progress(
        min(
            max(
                score,
                0.0,
            ),
            1.0,
        ),
        text=(
            f"Malignancy model score: "
            f"{score:.3f}"
        ),
    )


    st.caption(
        "The score is a model output, not a calibrated clinical probability."
    )


    if result[
        "prompt_unstable"
    ]:

        st.warning(
            "⚠️ The MedSAM contour changed noticeably under small "
            "changes to the prompt box. Expert review is recommended."
        )

    elif result[
        "score_uncertain"
    ]:

        st.warning(
            "⚠️ The classification score lies inside the "
            "validation-defined uncertainty region. "
            "Expert review is recommended."
        )

    else:

        st.success(
            "✓ The segmentation was stable and the prediction "
            "lies outside the validation-defined uncertainty region."
        )


    (
        summary_tab,
        segmentation_tab,
        context_tab,
        stability_tab,
        method_tab,
    ) = st.tabs([
        "Summary",
        "MedSAM segmentation",
        "10% shape context",
        "Prompt stability",
        "Method details",
    ])


    with summary_tab:

        st.image(
            result[
                "overlay"
            ],
            caption=(
                "Green = user box • "
                "Red = selected stable MedSAM lesion • "
                "Blue = validated 10% segmentation-shaped context"
            ),
            width="stretch",
        )

        st.info(
            "The green user box is only a prompt. "
            "The blue classifier region follows the MedSAM lesion shape "
            "and expands it by the validated 10% morphological margin."
        )


    with segmentation_tab:

        s1, s2 = st.columns(
            2
        )

        with s1:

            st.image(
                image_gray,
                caption="Original ultrasound",
                clamp=True,
                width="stretch",
            )

        with s2:

            st.image(
                result[
                    "segmentation_overlay"
                ],
                caption="Selected stable MedSAM segmentation",
                width="stretch",
            )


    with context_tab:

        c1, c2 = st.columns(
            2
        )

        with c1:

            st.image(
                result[
                    "overlay"
                ],
                caption="Lesion boundary and 10% shape-context boundary",
                width="stretch",
            )

        with c2:

            st.image(
                result[
                    "shape_roi"
                ],
                caption="Actual EfficientNet-B0 input",
                clamp=True,
                width="stretch",
            )

        st.write(
            f"Horizontal shape-dilation radius: "
            f"**{result['radius_x']} px**"
        )

        st.write(
            f"Vertical shape-dilation radius: "
            f"**{result['radius_y']} px**"
        )


    with stability_tab:

        st.metric(
            "Prompt stability",
            f"{prompt_stability:.3f}",
        )

        st.caption(
            "Prompt stability is the mean Dice agreement of the selected "
            "MedSAM mask with the small prompt-box perturbations."
        )

        scores = np.asarray(
            result[
                "variant_scores"
            ],
            dtype=float,
        )

        st.write(
            f"**Shape-model scores across prompt variants:** "
            f"{', '.join(f'{x:.3f}' for x in scores)}"
        )

        st.write(
            f"**Score range:** "
            f"{scores.min():.3f} – {scores.max():.3f}"
        )

        st.write(
            f"**Validated decision threshold:** "
            f"{CLASSIFICATION_THRESHOLD:.3f}"
        )

        if (
            scores.min()
            <
            CLASSIFICATION_THRESHOLD
            <=
            scores.max()
        ):

            st.warning(
                "Small prompt changes cross the classification threshold. "
                "This case should be treated as prompt-sensitive."
            )


    with method_tab:

        st.markdown(
            """
            <div class="pipeline-box">
            <b>Shape-aware inference pipeline</b><br><br>
            User lesion box
            → small prompt perturbations
            → MedSAM segmentations
            → select most stable MedSAM contour
            → fixed 10% segmentation-shaped dilation
            → EfficientNet-B0
            → validation-selected classification threshold
            → uncertainty + prompt-stability review rule
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            f"**Shape margin:** "
            f"{SHAPE_MARGIN*100:.0f}%"
        )

        st.write(
            f"**Decision threshold:** "
            f"{CLASSIFICATION_THRESHOLD:.4f}"
        )

        st.write(
            f"**Reliability cutoff:** "
            f"{RELIABILITY_CUTOFF:.4f}"
        )

        st.write(
            f"**Prompt-stability review threshold:** "
            f"{PROMPT_STABILITY_MIN:.2f}"
        )

        st.caption(
            "The prompt-stability check is a UI robustness safeguard. "
            "It does not alter the trained EfficientNet weights or the "
            "validation-selected classification threshold."
        )

else:

    st.caption(
        "Draw one lesion box and run the analysis to view "
        "MedSAM segmentation, the 10% shape-context ROI, "
        "prediction, and prompt-stability assessment."
    )
