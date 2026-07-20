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
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


# ==========================
# Unit conversion
# ==========================
def mb_to_gb(series: pd.Series) -> pd.Series:
    return series / 1024


def traffic_blocks_to_gb(series: pd.Series) -> pd.Series:
    """
    Historical name.

    Your CSV traffic values are in MB because CHUNK_MB = 0.25.
    Therefore MB -> GB = divide by 1024.
    """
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

        normalization_factor = (
            num_shards * n * chunks_per_shard * 0.25 / num_peers
        ) / 1024

        return series / normalization_factor

    elif metric == "Overall traffic OUT":
        num_shards = group["num_shards"].iloc[0]
        num_peers = group["num_peers"].iloc[0]
        chunks_per_shard = group["chunks_per_shard"].iloc[0]

        normalization_factor = (
            num_shards * chunks_per_shard * 0.25 / num_peers
        ) / 1024

        return series / normalization_factor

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
# Plot helpers
# ==========================
def save_single_plot(ax, folder_path, plot_name):
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, plot_name), dpi=300, bbox_inches="tight")
    plt.close()


def set_safe_ylim(ax, values, margin=1.05):
    y_max = values.max()

    if pd.isna(y_max) or y_max <= 0:
        ax.set_ylim(0, 1)
    else:
        ax.set_ylim(0, y_max * margin)


# ==========================
# Draw individual plots
# ==========================
def draw_individual_plots(group: pd.DataFrame, config_cols: list):

    group = rename_mechanisms(group)

    traffic_metrics = ["Overall traffic IN", "Overall traffic OUT"]
    min_max_metrics = ["Min repairing peer traffic", "Max repairing peer traffic"]

    avoided_metric = "Avoided Repair Traffic"

    # Backward compatibility if older CSV still has old name
    if avoided_metric not in group.columns and "Overall storage saved" in group.columns:
        group = group.rename(columns={"Overall storage saved": avoided_metric})

    storage_metrics = [
        "Storage Before Repair",
        "Storage After Repair",
        "Storage Saved After Repair",
    ]

    helper_metrics = ["Total Min Helper Traffic", "Total Max Helper Traffic"]

    safe_cfg = "_".join(safe_filename(group[c].iloc[0]) for c in config_cols)
    folder_path = f"Figures_shard_{safe_cfg}"
    os.makedirs(folder_path, exist_ok=True)
    draw_shard_phase_time_distributions(group, folder_path)
    draw_peer_storage_variation(group, folder_path)
    # ==========================
    # 1 & 2 Traffic IN/OUT
    # ==========================
    for normalized in [True, False]:
        for metric in traffic_metrics:

            if metric not in group.columns:
                continue

            fig, ax = plt.subplots(figsize=(4, 4))
            group_metric = group.copy()

            group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

            if normalized:
                group_metric[metric] = normalize_metric(
                    group_metric[metric],
                    metric,
                    group_metric
                )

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
                ax.set_ylim(0, 1.05)
                ax.set_yticks(np.linspace(0, 1, 6))
            else:
                y_max = group_metric[metric].max()
                ax.set_ylabel(f"{metric} (GB)", fontsize=9)
                ax.set_ylim(0, y_max * 1.05 if y_max > 0 else 1)
                ax.set_yticks(np.linspace(0, ax.get_ylim()[1], 10))

                if metric == "Overall traffic IN":
                    num_shards = group["num_shards"].iloc[0]
                    num_peers = group["num_peers"].iloc[0]
                    n = group["n"].iloc[0]

                    ax.legend(fontsize=8, loc="best")

            suffix = "normalized" if normalized else "raw"
            save_single_plot(ax, folder_path, f"{safe_filename(metric)}_{suffix}.png")

    # ==========================
    # 3 Repair traffic per peer
    # ==========================
    available_min_max = [m for m in min_max_metrics if m in group.columns]

    if available_min_max:
        fig, ax = plt.subplots(figsize=(4, 4))

        group_metric = group.copy()

        for metric in available_min_max:
            group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

        df_repair_combined = group_metric.melt(
            id_vars=["Mechanism"],
            value_vars=available_min_max,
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

        set_safe_ylim(ax, df_repair_combined["Traffic (GB)"])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Repair_traffic.png")

    # ==========================
    # 4 Avoided repair traffic
    # ==========================
    if avoided_metric in group.columns:

        fig, ax = plt.subplots(figsize=(4, 4))
        group_metric = group.copy()

        group_metric[avoided_metric] = traffic_blocks_to_gb(
            group_metric[avoided_metric]
        )

        sns.boxplot(
            data=group_metric,
            x="Mechanism",
            y=avoided_metric,
            hue="Mechanism",
            dodge=False,
            width=0.4,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("Avoided repair traffic (GB)", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group_metric[avoided_metric])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Avoided_Repair_Traffic.png")

    # ==========================
    # 4b Storage before / after / saved
    # ==========================
    available_storage_metrics = [
        m for m in storage_metrics
        if m in group.columns
    ]

    if available_storage_metrics:

        group_metric = group.copy()

        for metric in available_storage_metrics:
            group_metric[metric] = mb_to_gb(group_metric[metric])

        df_storage = group_metric.melt(
            id_vars=["Mechanism"],
            value_vars=available_storage_metrics,
            var_name="Storage Metric",
            value_name="Storage (GB)"
        )

        fig, ax = plt.subplots(figsize=(5, 4))

        sns.boxplot(
            data=df_storage,
            x="Mechanism",
            y="Storage (GB)",
            hue="Storage Metric",
            width=0.55,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("Storage (GB)", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, df_storage["Storage (GB)"])

        ax.legend(
            title="Metric",
            fontsize=7,
            title_fontsize=8,
            loc="best"
        )

        save_single_plot(ax, folder_path, "Storage_Before_After_Saved.png")

    # ==========================
    # 4c True storage saved only
    # ==========================
    if "Storage Saved After Repair" in group.columns:

        fig, ax = plt.subplots(figsize=(4, 4))
        group_metric = group.copy()

        group_metric["Storage Saved After Repair"] = mb_to_gb(
            group_metric["Storage Saved After Repair"]
        )

        sns.boxplot(
            data=group_metric,
            x="Mechanism",
            y="Storage Saved After Repair",
            hue="Mechanism",
            dodge=False,
            width=0.4,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel("True storage saved (GB)", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group_metric["Storage Saved After Repair"])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "True_Storage_Saved.png")

    # ==========================
    # 5 Helper traffic
    # ==========================
    available_helper_metrics = [m for m in helper_metrics if m in group.columns]

    if available_helper_metrics:
        fig, ax = plt.subplots(figsize=(4, 4))

        group_metric = group.copy()

        for metric in available_helper_metrics:
            group_metric[metric] = traffic_blocks_to_gb(group_metric[metric])

        df_helper_combined = group_metric.melt(
            id_vars=["Mechanism"],
            value_vars=available_helper_metrics,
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

        set_safe_ylim(ax, df_helper_combined["Traffic (GB)"])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Helper_Min_Max.png")

    # ==========================
    # 6 Total repair traffic
    # ==========================
    if "Overall repair traffic" in group.columns:

        fig, ax = plt.subplots(figsize=(4, 4))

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
        ax.set_ylabel("Total repair traffic (GB)", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group_metric["Overall repair traffic"])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, "Total_Repair_Traffic.png")

    # ==========================
    # 7 Repair time per mechanism
    # ==========================
    if "Total Repair Time" in group.columns:
        fig, ax = plt.subplots(figsize=(4, 4))

        # Keep the same order as the other plots
        mechanism_order = group["Mechanism"].drop_duplicates().tolist()

        sns.barplot(
            data=group,
            x="Mechanism",
            y="Total Repair Time",
            order=mechanism_order,
            estimator=np.mean,
            errorbar=None,
            hue="Mechanism",
            palette="Set2",
            dodge=False,
            legend=False,
            ax=ax,
        )

        ax.set_xlabel("")
        ax.set_ylabel("Total repair time", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group["Total Repair Time"])

        save_single_plot(
            ax,
            folder_path,
            "RepairTime_per_Mechanism.png",
        )


def draw_repair_time_vs_duplication(df: pd.DataFrame):

    df = rename_mechanisms(df)

    if "Total Repair Time" not in df.columns or "target_dup" not in df.columns:
        return

    config_cols_without_dup = [
        "num_peers",
        "num_shards",
        "chunks_per_shard",
        "n",
        "k",
        "num_tiers",
        "min_bandwidth",
        "max_bandwidth",
        "min_peer_incoming_bandwidth",
        "max_peer_incoming_bandwidth",
        "min_peer_outgoing_bandwidth",
        "max_peer_outgoing_bandwidth"
    ]

    grouped = df.groupby(config_cols_without_dup)

    print(f"Total groups for repair-time-vs-duplication plot: {grouped.ngroups}")

    for _, group in grouped:

        if group["target_dup"].nunique() < 2:
            continue

        safe_cfg = "_".join(
            safe_filename(group[c].iloc[0])
            for c in config_cols_without_dup
        )

        folder_path = f"Figures_shard_{safe_cfg}"
        os.makedirs(folder_path, exist_ok=True)

        fig, ax = plt.subplots(figsize=(4, 4))

        sns.boxplot(
            data=group,
            x="target_dup",
            y="Total Repair Time",
            hue="Mechanism",
            width=0.55,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("Duplication factor", fontsize=9)
        ax.set_ylabel("Total repair time", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group["Total Repair Time"])

        ax.legend(
            title="Mechanism",
            fontsize=8,
            title_fontsize=8,
            loc="best"
        )

        save_single_plot(
            ax,
            folder_path,
            "RepairTime_vs_DuplicationFactor.png"
        )


def draw_storage_saved_vs_duplication(df: pd.DataFrame):

    df = rename_mechanisms(df)

    metric = "Storage Saved After Repair"

    if metric not in df.columns or "target_dup" not in df.columns:
        return

    config_cols_without_dup = [
        "num_peers",
        "num_shards",
        "chunks_per_shard",
        "n",
        "k",
        "num_tiers",
        "min_bandwidth",
        "max_bandwidth",
        "min_peer_incoming_bandwidth",
        "max_peer_incoming_bandwidth",
        "min_peer_outgoing_bandwidth",
        "max_peer_outgoing_bandwidth"
    ]

    grouped = df.groupby(config_cols_without_dup)

    print(f"Total groups for storage-saved-vs-duplication plot: {grouped.ngroups}")

    for _, group in grouped:

        if group["target_dup"].nunique() < 2:
            continue

        group_metric = group.copy()
        group_metric[metric] = mb_to_gb(group_metric[metric])

        safe_cfg = "_".join(
            safe_filename(group[c].iloc[0])
            for c in config_cols_without_dup
        )

        folder_path = f"Figures_shard_{safe_cfg}"
        os.makedirs(folder_path, exist_ok=True)

        fig, ax = plt.subplots(figsize=(4, 4))

        sns.boxplot(
            data=group_metric,
            x="target_dup",
            y=metric,
            hue="Mechanism",
            width=0.55,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("Duplication factor", fontsize=9)
        ax.set_ylabel("True storage saved (GB)", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group_metric[metric])

        ax.legend(
            title="Mechanism",
            fontsize=8,
            title_fontsize=8,
            loc="best"
        )

        save_single_plot(
            ax,
            folder_path,
            "StorageSaved_vs_DuplicationFactor.png"
        )


def draw_repair_time_vs_num_peers(df: pd.DataFrame):

    df = rename_mechanisms(df)

    if "Total Repair Time" not in df.columns or "num_peers" not in df.columns:
        return

    config_cols_without_num_peers = [
        "num_shards",
        "chunks_per_shard",
        "target_dup",
        "n",
        "k",
        "num_tiers",
        "min_bandwidth",
        "max_bandwidth",
        "min_peer_incoming_bandwidth",
        "max_peer_incoming_bandwidth",
        "min_peer_outgoing_bandwidth",
        "max_peer_outgoing_bandwidth"
    ]

    grouped = df.groupby(config_cols_without_num_peers)

    print(f"Total groups for repair-time-vs-num-peers plot: {grouped.ngroups}")

    for _, group in grouped:

        if group["num_peers"].nunique() < 2:
            continue

        safe_cfg = "_".join(
            safe_filename(group[c].iloc[0])
            for c in config_cols_without_num_peers
        )

        folder_path = f"Figures_shard_num_peers_{safe_cfg}"
        os.makedirs(folder_path, exist_ok=True)

        fig, ax = plt.subplots(figsize=(4, 4))

        sns.boxplot(
            data=group,
            x="num_peers",
            y="Total Repair Time",
            hue="Mechanism",
            width=0.55,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("Number of peers", fontsize=9)
        ax.set_ylabel("Total repair time", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group["Total Repair Time"])

        ax.legend(
            title="Mechanism",
            fontsize=8,
            title_fontsize=8,
            loc="best"
        )

        save_single_plot(
            ax,
            folder_path,
            "RepairTime_vs_NumPeers.png"
        )



def _explode_phase_times(
    group: pd.DataFrame,
    time_col: str,
    value_name: str,
) -> pd.DataFrame:
    rows = []

    for _, row in group.iterrows():
        mechanism = row["Mechanism"]
        raw_value = row.get(time_col, "")

        if pd.isna(raw_value) or str(raw_value).strip() == "":
            continue

        times = [
            float(x)
            for x in str(raw_value).split(",")
            if str(x).strip() != ""
        ]

        for shard_idx, t in enumerate(times):
            rows.append({
                "Mechanism": mechanism,
                "Shard Index": shard_idx,
                value_name: t,
            })

    return pd.DataFrame(rows)

def _explode_peer_storage_values(
    group: pd.DataFrame,
    storage_col: str,
    phase_name: str,
) -> pd.DataFrame:
    rows = []

    for run_id, (_, row) in enumerate(group.iterrows()):
        mechanism = row["Mechanism"]
        raw_value = row.get(storage_col, "")

        if pd.isna(raw_value) or str(raw_value).strip() == "":
            continue

        values = [
            float(x.strip())
            for x in str(raw_value).split(",")
            if x.strip() != ""
        ]

        for peer_idx, chunks in enumerate(values):
            rows.append({
                "Run ID": run_id,
                "Mechanism": mechanism,
                "Peer Index": peer_idx,
                "Phase": phase_name,
                "Storage Chunks": chunks,
                "Storage MB": chunks * 0.25,
                "Storage GB": chunks * 0.25 / 1024,
            })

    return pd.DataFrame(rows)


def draw_peer_storage_variation(group: pd.DataFrame, folder_path: str):
    group = rename_mechanisms(group)

    before_col = "Peer Storage Before"
    after_col = "Peer Storage After"

    if before_col not in group.columns or after_col not in group.columns:
        return

    before_df = _explode_peer_storage_values(
        group=group,
        storage_col=before_col,
        phase_name="Before repair",
    )

    after_df = _explode_peer_storage_values(
        group=group,
        storage_col=after_col,
        phase_name="After repair",
    )

    storage_df = pd.concat([before_df, after_df], ignore_index=True)

    if storage_df.empty:
        return

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.boxplot(
        data=storage_df,
        x="Mechanism",
        y="Storage GB",
        hue="Phase",
        width=0.55,
        palette="Set2",
        linewidth=0.8,
        fliersize=2,
        ax=ax,
    )

    ax.set_xlabel("")
    ax.set_ylabel("Unique data stored per peer (GB)", fontsize=9)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    set_safe_ylim(ax, storage_df["Storage GB"])

    per_run_totals = (
        storage_df
        .groupby(["Mechanism", "Run ID", "Phase"])["Storage MB"]
        .sum()
        .reset_index()
        .pivot_table(
            index=["Mechanism", "Run ID"],
            columns="Phase",
            values="Storage MB",
            aggfunc="first",
        )
        .reset_index()
    )

    if (
        "Before repair" in per_run_totals.columns
        and "After repair" in per_run_totals.columns
    ):
        per_run_totals["Difference MB"] = (
            per_run_totals["Before repair"]
            - per_run_totals["After repair"]
        )

        summary = (
            per_run_totals
            .groupby("Mechanism")["Difference MB"]
            .mean()
        )

        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.15)

        ticks = ax.get_xticks()
        labels = [t.get_text() for t in ax.get_xticklabels()]

        for x, label in zip(ticks, labels):
            if label not in summary.index:
                continue

            diff_mb = summary.loc[label]

            ax.text(
                x,
                ymax * 1.04,
                f"{diff_mb:.1f} MB",
                ha="center",
                va="bottom",
                fontsize=6,
                fontweight="bold",
            )

    ax.legend(
        title="Phase",
        fontsize=7,
        title_fontsize=8,
        loc="best",
    )

    save_single_plot(
        ax,
        folder_path,
        "Peer_Storage_Variation_Before_After.png",
    )

def draw_shard_phase_time_distributions(group: pd.DataFrame, folder_path: str):
    group = rename_mechanisms(group)

    phase_configs = [
        ("Download Time", "Download time per shard", "Shard_Download_Time_Distribution.png"),
        ("Send Time", "Send time per shard", "Shard_Send_Time_Distribution.png"),
    ]

    for time_col, ylabel, filename in phase_configs:
        if time_col not in group.columns:
            continue

        phase_df = _explode_phase_times(
            group=group,
            time_col=time_col,
            value_name=ylabel,
        )

        if phase_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(4, 4))

        sns.boxplot(
            data=phase_df,
            x="Mechanism",
            y=ylabel,
            hue="Mechanism",
            dodge=False,
            width=0.45,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax,
        )

        ax.set_xlabel("")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, phase_df[ylabel])

        if ax.legend_:
            ax.legend_.remove()

        save_single_plot(ax, folder_path, filename)


def draw_storage_saved_vs_num_peers(df: pd.DataFrame):

    df = rename_mechanisms(df)

    metric = "Storage Saved After Repair"

    if metric not in df.columns or "num_peers" not in df.columns:
        return

    config_cols_without_num_peers = [
        "num_shards",
        "chunks_per_shard",
        "target_dup",
        "n",
        "k",
        "num_tiers",
        "min_bandwidth",
        "max_bandwidth",
        "min_peer_incoming_bandwidth",
        "max_peer_incoming_bandwidth",
        "min_peer_outgoing_bandwidth",
        "max_peer_outgoing_bandwidth"
    ]

    grouped = df.groupby(config_cols_without_num_peers)

    print(f"Total groups for storage-saved-vs-num-peers plot: {grouped.ngroups}")

    for _, group in grouped:

        if group["num_peers"].nunique() < 2:
            continue

        group_metric = group.copy()
        group_metric[metric] = mb_to_gb(group_metric[metric])

        safe_cfg = "_".join(
            safe_filename(group[c].iloc[0])
            for c in config_cols_without_num_peers
        )

        folder_path = f"Figures_shard_num_peers_{safe_cfg}"
        os.makedirs(folder_path, exist_ok=True)

        fig, ax = plt.subplots(figsize=(4, 4))

        sns.boxplot(
            data=group_metric,
            x="num_peers",
            y=metric,
            hue="Mechanism",
            width=0.55,
            palette="Set2",
            linewidth=0.8,
            fliersize=2,
            ax=ax
        )

        ax.set_xlabel("Number of peers", fontsize=9)
        ax.set_ylabel("True storage saved (GB)", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        set_safe_ylim(ax, group_metric[metric])

        ax.legend(
            title="Mechanism",
            fontsize=8,
            title_fontsize=8,
            loc="best"
        )

        save_single_plot(
            ax,
            folder_path,
            "StorageSaved_vs_NumPeers.png"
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
        "size_variation",
        "min_peer_incoming_bandwidth",
        "max_peer_incoming_bandwidth",
        "min_peer_outgoing_bandwidth",
        "max_peer_outgoing_bandwidth"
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
    draw_repair_time_vs_duplication(df)
    draw_repair_time_vs_num_peers(df)
    draw_storage_saved_vs_duplication(df)
    draw_storage_saved_vs_num_peers(df)