import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import re
import os

def setup_style():
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=0.9
    )

def safe_filename(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(s))

# ==========================
# Unit conversion
# ==========================
def traffic_blocks_to_gb(series: pd.Series) -> pd.Series:
    """Convert traffic from 256 KB blocks to GB"""
    return series / 1024

# ==========================
# Normalization placeholders
# ==========================
def normalize_metric(series: pd.Series, metric: str, group: pd.DataFrame) -> pd.Series:
    if metric == "Overall traffic IN":
        num_shards = group["num_shards"].iloc[0]
        num_peers = group["num_peers"].iloc[0]
        chunks_per_shard = group["chunks_per_shard"].iloc[0]
        n = group["n"].iloc[0]
        normalization_factor = traffic_blocks_to_gb((num_shards * n * chunks_per_shard * 0.25) / num_peers)
        return series / normalization_factor
    elif metric == "Overall traffic OUT":
        num_shards = group["num_shards"].iloc[0]
        num_peers = group["num_peers"].iloc[0]
        chunks_per_shard = group["chunks_per_shard"].iloc[0]
        normalization_factor = traffic_blocks_to_gb((num_shards * chunks_per_shard * 0.25) / num_peers)
        return series / normalization_factor
    else:
        return series

# ==========================
# Mechanism renaming
# ==========================
MECH_RENAME = {
    "best_similarities_fit": "MSR",
    "random_best_fit": "RBR",
    "similarities_balanced": "SBR"
}

def rename_mechanisms(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Mechanism"] = df["Mechanism"].map(MECH_RENAME).fillna(df["Mechanism"])
    return df

# ==========================
# Save single plot helper
# ==========================
def save_single_plot(ax, folder_path, plot_name):
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, plot_name), dpi=300, bbox_inches="tight")
    plt.close()

# ==========================
# Draw individual plots
# ==========================
def draw_individual_plots(group: pd.DataFrame, config_cols: list):

    group = rename_mechanisms(group)

    traffic_metrics = ["Overall traffic IN", "Overall traffic OUT"]
    min_max_metrics = ["Min repairing peer traffic", "Max repairing peer traffic"]
    storage_metric = "Overall storage saved"
    helper_metrics = ["Total Min Helper Traffic", "Total Max Helper Traffic"]

    config_label = ", ".join(f"{c}={group[c].iloc[0]}" for c in config_cols)
    safe_cfg = "_".join(safe_filename(group[c].iloc[0]) for c in config_cols)
    #safe_cfg = safe_filename(group["name"].iloc[0])
    folder_path = f"Figures_shard_{safe_cfg}"
    os.makedirs(folder_path, exist_ok=True)

    # ==========================
    # 1 & 2 Traffic IN/OUT
    # ==========================
    for normalized in [True, False]:
        for metric in traffic_metrics:

            fig, ax = plt.subplots(figsize=(4,4))
            group_metric = group.copy()

            group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

            if normalized:
                group_metric[metric] = normalize_metric(group_metric[metric], metric, group_metric)

            sns.boxplot(
                data=group_metric,
                x="Mechanism",
                y=metric,
                hue="Mechanism",
                dodge=False,
                width=0.4,
                linewidth=0.8,
                fliersize=2,
                palette="Set2",
                ax=ax
            )

            if ax.legend_:
                ax.legend_.remove()

            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=25, labelsize=8)
            ax.tick_params(axis="y", labelsize=8)

            if normalized:
                ax.set_ylabel(f"{metric} (normalized)", fontsize=9)
                ax.set_ylim(0,1.05)
                ax.set_yticks(np.linspace(0,1,6))
            else:
                y_max = group_metric[metric].max()
                ax.set_ylabel(f"{metric} (GB)", fontsize=9)
                ax.set_ylim(0,y_max*1.05)
                ax.set_yticks(np.linspace(0,ax.get_ylim()[1],10))

                if metric == "Overall traffic IN":
                    num_shards = group["num_shards"].iloc[0]
                    num_peers = group["num_peers"].iloc[0]
                    n = group["n"].iloc[0]

                    expected_traffic_gb = (num_shards * 100 * n * 0.25 / num_peers) / 1024

                    ax.axhline(
                        expected_traffic_gb,
                        color="red",
                        linestyle="--",
                        linewidth=1,
                        label=f"Expected traffic: {expected_traffic_gb:.2f} GB"
                    )

                    ax.legend(fontsize=8, loc="best")

            suffix = "normalized" if normalized else "raw"

            save_single_plot(
                ax,
                folder_path,
                f"{metric}_{suffix}.png"
            )

    # ==========================
    # 3 Repair traffic (combined min + max together per mechanism)
    # ==========================
    fig, ax = plt.subplots(figsize=(4,4))

    group_metric = group.copy()

    for metric in min_max_metrics:
        group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

    df_repair_combined = group_metric.melt(
        id_vars=["Mechanism"],
        value_vars=min_max_metrics,
        var_name="Repair Traffic Type",
        value_name="Traffic (GB)"
    )

    sns.boxplot(
        data=df_repair_combined,
        x="Mechanism",
        y="Traffic (GB)",
        hue="Mechanism",
        dodge=False,
        width=0.4,
        palette="Set2",
        linewidth=0.8,
        fliersize=2,
        ax=ax
    )

    ax.set_xlabel("")
    ax.set_ylabel("Repair traffic per peer (GB)", fontsize=9)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    if not df_repair_combined.empty:
        ax.set_ylim(0, df_repair_combined["Traffic (GB)"].max() * 1.05)

    if ax.legend_:
        ax.legend_.remove()

    save_single_plot(ax, folder_path, "Repair_traffic.png")

    # ==========================
    # 4 Storage saved
    # ==========================
    if storage_metric in group.columns:

        fig, ax = plt.subplots(figsize=(4,4))

        group_metric = group.copy()

        group_metric[storage_metric] = traffic_blocks_to_gb(group_metric[storage_metric])

        sns.boxplot(
            data=group_metric,
            x="Mechanism",
            y=storage_metric,
            hue="Mechanism",
            dodge=False,
            width=0.4,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("Storage saved (GB)", fontsize=9)

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", labelsize=8)

        ax.set_ylim(0, group_metric[storage_metric].max()*1.05)

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Storage_saved.png")

    # ==========================
    # 5 Helper traffic (combined min + max together per mechanism)
    # ==========================
    fig, ax = plt.subplots(figsize=(4,4))

    group_metric = group.copy()

    for metric in helper_metrics:
        group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

    df_helper_combined = group_metric.melt(
        id_vars=["Mechanism"],
        value_vars=helper_metrics,
        var_name="Helper Traffic Type",
        value_name="Traffic (GB)"
    )

    sns.boxplot(
        data=df_helper_combined,
        x="Mechanism",
        y="Traffic (GB)",
        hue="Mechanism",
        dodge=False,
        width=0.4,
        palette="Set2",
        linewidth=0.8,
        fliersize=2,
        ax=ax
    )

    ax.set_xlabel("")
    ax.set_ylabel("Helper traffic (GB)", fontsize=9)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    if not df_helper_combined.empty:
        ax.set_ylim(0, df_helper_combined["Traffic (GB)"].max() * 1.05)

    if ax.legend_:
        ax.legend_.remove()

    save_single_plot(ax, folder_path, "Helper_Min_Max.png")

    # ==========================
    # 6 Total repair traffic
    # ==========================
    if "Overall repair traffic" in group.columns:

        fig, ax = plt.subplots(figsize=(4,4))

        group_metric = group.copy()

        group_metric["Overall repair traffic"] = traffic_blocks_to_gb(
            group_metric["Overall repair traffic"]
        )

        sns.boxplot(
            data=group_metric,
            x="Mechanism",
            y="Overall repair traffic",
            hue="Mechanism",
            dodge=False,
            width=0.4,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("Total Repair Traffic (GB)", fontsize=9)

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", labelsize=8)

        ax.set_ylim(0, group_metric["Overall repair traffic"].max()*1.05)

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Total_Repair_Traffic.png")

    # ==========================
    # 7 Repair time per mechanism
    # ==========================
    if "Total Repair Time" in group.columns:

        fig, ax = plt.subplots(figsize=(4, 4))

        group_metric = group.copy()

        sns.boxplot(
            data=group_metric,
            x="Mechanism",
            y="Total Repair Time",
            hue="Mechanism",
            dodge=False,
            width=0.4,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("Total Repair Time", fontsize=9)

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", labelsize=8)

        ax.set_ylim(0, group_metric["Total Repair Time"].max() * 1.05)

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(
            ax,
            folder_path,
            "RepairTime_per_Mechanism.png"
        )

# ==========================
# Driver
# ==========================
def plot_traffic_metrics(df: pd.DataFrame):

    config_cols = [
        "num_peers",
        "num_shards",
        "chunks_per_shard",
        "target_dup",
        "n",
        "k",
        "num_tiers",
        "min_bandwidth",
        "max_bandwidth",
        "peer_incoming_bandwidth",
        "peer_outgoing_bandwidth"
    ]

    grouped = df.groupby(config_cols)

    print(f"Total unique experiment groups: {grouped.ngroups}")

    for _, group in grouped:
        draw_individual_plots(group, config_cols)

# ==========================
# Main
# ==========================
if __name__ == "__main__":

    df = pd.read_csv("shard.csv")

    setup_style()

    plot_traffic_metrics(df)