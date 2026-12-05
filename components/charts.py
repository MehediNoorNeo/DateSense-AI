"""Reusable Plotly visualization components styled for DateSense AI."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.constants import (
    CLASS_CHART_PALETTE,
    CLASS_NAMES,
    COLORS,
    TRAINING_LOSS_HISTORY,
)


def _apply_research_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    xaxis_title: str = "",
    yaxis_title: str = "",
) -> go.Figure:
    """Apply consistent DateSense AI typography, palette, and spacing to a Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Inter, sans-serif", "size": 15, "color": COLORS["deep_green"]},
            "x": 0.0,
            "xanchor": "left",
        }
        if title
        else None,
        font={"family": "Inter, sans-serif", "size": 12, "color": COLORS["dark_text"]},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 48, "r": 24, "t": 46 if title else 24, "b": 48},
        xaxis={
            "title": xaxis_title,
            "gridcolor": "#ECF0EA",
            "linecolor": COLORS["border_subtle"],
            "zeroline": False,
        },
        yaxis={
            "title": yaxis_title,
            "gridcolor": "#ECF0EA",
            "linecolor": COLORS["border_subtle"],
            "zeroline": False,
        },
        hoverlabel={
            "bgcolor": COLORS["deep_green"],
            "font_size": 12,
            "font_family": "Inter, sans-serif",
            "font_color": "#FFFFFF",
        },
    )
    return fig


def create_class_distribution_chart(distribution_df: pd.DataFrame) -> go.Figure:
    """Create a vertical bar chart showing variety counts and percentage shares."""
    ordered_df = distribution_df.set_index("Variety").reindex(CLASS_NAMES).reset_index()

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered_df["Variety"],
                y=ordered_df["Count"],
                text=[
                    f"{cnt}<br>({pct:.1f}%)"
                    for cnt, pct in zip(ordered_df["Count"], ordered_df["Percentage"])
                ],
                textposition="outside",
                marker_color=CLASS_CHART_PALETTE,
                customdata=ordered_df["Percentage"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Records: %{y}<br>"
                    "Dataset Share: %{customdata:.2f}%<extra></extra>"
                ),
            )
        ]
    )
    _apply_research_layout(
        fig,
        title="Date Fruit Variety Distribution (n = 898)",
        height=400,
        xaxis_title="Date Fruit Variety",
        yaxis_title="Number of Samples",
    )
    max_count = int(ordered_df["Count"].max())
    fig.update_yaxes(range=[0, max_count * 1.18])
    return fig


def create_probability_bar_chart(sorted_probs_pct: list[tuple[str, float]]) -> go.Figure:
    """Create a horizontal probability bar chart across all 7 varieties."""
    ordered = list(reversed(sorted_probs_pct))
    varieties = [item[0] for item in ordered]
    probs = [item[1] for item in ordered]
    bar_colors = [
        COLORS["forest_green"] if idx == len(varieties) - 1 else COLORS["sage_green"]
        for idx in range(len(varieties))
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=probs,
                y=varieties,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{p:.2f}%" for p in probs],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Softmax Probability: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    _apply_research_layout(
        fig,
        title="Softmax Probability Distribution Across Varieties",
        height=340,
        xaxis_title="Predicted Probability (%)",
        yaxis_title="",
    )
    fig.update_xaxes(range=[0, 114])
    return fig


def create_batch_distribution_chart(results_df: pd.DataFrame) -> go.Figure:
    """Create a bar chart of predicted varieties from a batch inference run."""
    counts = results_df["Predicted Class"].value_counts()
    total = len(results_df)
    plot_df = pd.DataFrame(
        {
            "Variety": counts.index.tolist(),
            "Count": counts.values.tolist(),
            "Percentage": [(c / total) * 100.0 for c in counts.values],
        }
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["Variety"],
                y=plot_df["Count"],
                marker_color=COLORS["forest_green"],
                text=[
                    f"{cnt} ({pct:.1f}%)"
                    for cnt, pct in zip(plot_df["Count"], plot_df["Percentage"])
                ],
                textposition="outside",
                customdata=plot_df["Percentage"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Predicted Records: %{y}<br>"
                    "Batch Share: %{customdata:.2f}%<extra></extra>"
                ),
            )
        ]
    )
    _apply_research_layout(
        fig,
        title="Predicted Variety Distribution (Uploaded Batch)",
        height=360,
        xaxis_title="Predicted Variety",
        yaxis_title="Record Count",
    )
    fig.update_yaxes(range=[0, max(plot_df["Count"]) * 1.2])
    return fig


def create_feature_histogram(df: pd.DataFrame, feature_name: str, nbins: int = 30) -> go.Figure:
    """Create a histogram with a box marginal for single-feature distribution analysis."""
    fig = px.histogram(
        df,
        x=feature_name,
        nbins=nbins,
        marginal="box",
        color_discrete_sequence=[COLORS["forest_green"]],
    )
    _apply_research_layout(
        fig,
        title=f"Distribution of {feature_name}",
        height=400,
        xaxis_title=feature_name,
        yaxis_title="Frequency",
    )
    return fig


def create_feature_scatter_plot(
    df: pd.DataFrame,
    x_feature: str,
    y_feature: str,
) -> go.Figure:
    """Create an interactive scatter plot comparing two numerical features by class."""
    color_map = {
        cls_name: CLASS_CHART_PALETTE[idx]
        for idx, cls_name in enumerate(CLASS_NAMES)
    }
    fig = px.scatter(
        df,
        x=x_feature,
        y=y_feature,
        color="Class",
        color_discrete_map=color_map,
        category_orders={"Class": CLASS_NAMES},
        opacity=0.82,
        hover_data=["AREA", "PERIMETER", "ASPECT_RATIO"],
    )
    fig.update_traces(marker={"size": 7, "line": {"width": 0.5, "color": "#FFFFFF"}})
    _apply_research_layout(
        fig,
        title=f"{y_feature} vs. {x_feature} by Date Fruit Variety",
        height=460,
        xaxis_title=x_feature,
        yaxis_title=y_feature,
    )
    fig.update_layout(legend={"title": "Variety", "orientation": "v"})
    return fig


def create_correlation_heatmap(df: pd.DataFrame, features: list[str]) -> go.Figure:
    """Create an interactive diverging Pearson correlation heatmap across selected features."""
    corr_matrix = df[features].corr().round(3)

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            zmin=-1.0,
            zmax=1.0,
            colorscale=[
                [0.0, COLORS["harvest_gold"]],
                [0.5, COLORS["off_white"]],
                [1.0, COLORS["forest_green"]],
            ],
            colorbar={"title": "Pearson r", "thickness": 14},
            hovertemplate=(
                "X: <b>%{x}</b><br>"
                "Y: <b>%{y}</b><br>"
                "Correlation (r): <b>%{z:.3f}</b><extra></extra>"
            ),
        )
    )
    _apply_research_layout(
        fig,
        title=f"Pearson Correlation Matrix ({len(features)} Numerical Features)",
        height=740 if len(features) > 20 else 500,
    )
    fig.update_xaxes(tickangle=-45, tickfont={"size": 10})
    fig.update_yaxes(tickfont={"size": 10}, autorange="reversed")
    fig.update_layout(margin={"l": 115, "r": 30, "t": 50, "b": 115})
    return fig


def create_classwise_feature_plot(
    df: pd.DataFrame,
    feature_name: str,
    plot_type: str = "Box Plot",
) -> go.Figure:
    """Compare one numerical feature across all 7 fruit varieties."""
    color_map = {
        cls_name: CLASS_CHART_PALETTE[idx]
        for idx, cls_name in enumerate(CLASS_NAMES)
    }

    if plot_type == "Violin Plot":
        fig = px.violin(
            df,
            x="Class",
            y=feature_name,
            color="Class",
            box=True,
            points="outliers",
            color_discrete_map=color_map,
            category_orders={"Class": CLASS_NAMES},
        )
    else:
        fig = px.box(
            df,
            x="Class",
            y=feature_name,
            color="Class",
            points="outliers",
            color_discrete_map=color_map,
            category_orders={"Class": CLASS_NAMES},
        )

    _apply_research_layout(
        fig,
        title=f"{feature_name} Across Date Fruit Varieties ({plot_type})",
        height=430,
        xaxis_title="Date Fruit Variety",
        yaxis_title=feature_name,
    )
    fig.update_layout(showlegend=False)
    return fig


def create_training_loss_chart() -> go.Figure:
    """Plot the exact 100-epoch CrossEntropyLoss curve recorded in ANN_classifier.ipynb."""
    epochs = list(range(1, len(TRAINING_LOSS_HISTORY) + 1))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=epochs,
                y=TRAINING_LOSS_HISTORY,
                mode="lines",
                line={"color": COLORS["forest_green"], "width": 2.6},
                fill="tozeroy",
                fillcolor="rgba(120, 148, 119, 0.16)",
                hovertemplate="Epoch %{x}<br>Training Loss: %{y:.6f}<extra></extra>",
            )
        ]
    )
    _apply_research_layout(
        fig,
        title="ANN Training Loss Across 100 Epochs (CrossEntropyLoss)",
        height=390,
        xaxis_title="Epoch",
        yaxis_title="Training Loss",
    )
    fig.update_xaxes(range=[1, 100])
    return fig


def create_confusion_matrix_chart(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
) -> go.Figure:
    """Render an annotated confusion matrix heatmap on the held-out test set."""
    cm_arr = np.asarray(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_arr,
            x=class_names,
            y=class_names,
            text=cm_arr,
            texttemplate="%{text}",
            textfont={"size": 13, "family": "Inter, sans-serif"},
            colorscale=[
                [0.0, COLORS["off_white"]],
                [0.3, COLORS["soft_green"]],
                [0.65, COLORS["sage_green"]],
                [1.0, COLORS["forest_green"]],
            ],
            colorbar={"title": "Samples", "thickness": 14},
            hovertemplate=(
                "Actual: <b>%{y}</b><br>"
                "Predicted: <b>%{x}</b><br>"
                "Count: <b>%{z}</b><extra></extra>"
            ),
        )
    )
    _apply_research_layout(
        fig,
        title="Confusion Matrix on Held-Out Test Split (n = 180)",
        height=460,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(margin={"l": 80, "r": 30, "t": 50, "b": 70})
    return fig


def create_accuracy_comparison_chart(train_pct: float, test_pct: float) -> go.Figure:
    """Compare verified training and testing accuracy percentages."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Training Split (n = 718)", "Testing Split (n = 180)"],
                y=[train_pct, test_pct],
                width=0.45,
                marker_color=[COLORS["forest_green"], COLORS["harvest_gold"]],
                text=[f"{train_pct:.2f}%", f"{test_pct:.2f}%"],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.2f}%<extra></extra>",
            )
        ]
    )
    _apply_research_layout(
        fig,
        title="Training vs. Testing Accuracy Comparison",
        height=340,
        xaxis_title="Evaluation Split",
        yaxis_title="Accuracy (%)",
    )
    fig.update_yaxes(range=[0, 112])
    return fig
