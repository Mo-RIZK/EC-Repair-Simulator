"""Plot simulator results, holding all other configuration parameters fixed."""
import argparse
import ast
import hashlib
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALIASES = {'Balanced': 'BAL', 'SIM_WithoutLoad': 'DEDUP'}
ORDER = ['BAL', 'DEDUP', 'ASC', 'APOLLO']
METRICS = {
    'Total Repair Time': ('Repair time (s)', 1),
    **{c: (c + ' (GiB)', 1024) for c in (
        'Overall repair traffic', 'Overall traffic IN', 'Overall traffic OUT',
        'Avoided Repair Traffic', 'Storage Before Repair', 'Storage After Repair',
        'Storage Saved After Repair', 'Min repairing peer traffic',
        'Max repairing peer traffic', 'Total Max Helper Traffic', 'Total Min Helper Traffic')},
    'Max contributor: count': ('Maximum contributor count', 1),
    'Min contributor: count': ('Minimum contributor count', 1),
    'Mean Download Time': ('Mean shard download time (s)', 1),
    'Mean Send Time': ('Mean shard send time (s)', 1),
}
ARRAYS = {'Download Time': ('Shard download time (s)', 1),
          'Send Time': ('Shard send time (s)', 1),
          'Peer Storage Before': ('Peer storage before repair (GiB)', 4096),
          'Peer Storage After': ('Peer storage after repair (GiB)', 4096)}
EXCLUDED = set(METRICS) | set(ARRAYS) | {
    'Mechanism', 'Repair Peer', 'name', 'seed', 'strategies', 'num_shards',
    'failed_shard_capacity_mib', 'Environment', 'n', 'k', 'network', 'environment'}
LABELS = {'target_dup': 'Duplication ratio', 'network_configuration': 'Network environment',
          'rs': 'Reed–Solomon configuration', 'num_peers': 'Number of peers',
          'total_mb': 'Original dataset size (MiB)', 'chunks_per_shard': 'Chunks per shard',
          'file_count': 'Number of files', 'size_variation': 'File size variation'}


def slug(value):
    return re.sub(r'[^a-zA-Z0-9_-]+', '_', str(value)).strip('_') or 'all'


def parse_values(value):
    if pd.isna(value) or not str(value).strip():
        return []
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple)):
            return [float(v) for v in parsed]
        return [float(parsed)]
    except (ValueError, SyntaxError, TypeError):
        return [float(v) for v in str(value).split(',') if v.strip()]


def load_results(path):
    df = pd.read_csv(path)
    if 'Mechanism' not in df:
        raise ValueError('Missing Mechanism column in shard.csv')
    df['Mechanism'] = df['Mechanism'].replace(ALIASES)
    if {'n', 'k'} <= set(df):
        df['rs'] = [f'RS({n},{k})' for n, k in zip(df.n, df.k)]
    env = df.get('environment', df.get('Environment', pd.Series('Network', index=df.index)))
    if 'network' in df:
        # Distinguish changed network definitions even when names are reused.
        network = df['network'].map(lambda x: repr(sorted(ast.literal_eval(x).items())) if isinstance(x, str) else str(x))
        df['network_configuration'] = env.astype(str)
        for name in env.unique():
            mask = env == name
            if network[mask].nunique() > 1:
                df.loc[mask, 'network_configuration'] = [f'{name} ({v})' for v in network[mask]]
    else:
        df['network_configuration'] = env.astype(str)
    for col, target in [('Download Time', 'Mean Download Time'), ('Send Time', 'Mean Send Time')]:
        if col in df:
            df[target] = df[col].map(lambda v: np.mean(a) if (a := parse_values(v)) else np.nan)
    for col in METRICS.keys() & set(df):
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df


def groups(df, columns):
    if not columns:
        yield (), df
    else:
        yield from df.groupby(columns[0] if len(columns) == 1 else columns, dropna=False, sort=False)


def folder_for(root, columns, key):
    key = key if isinstance(key, tuple) else (key,)
    description = dict(zip(columns, key))
    digest = hashlib.sha256(repr(description).encode()).hexdigest()[:12]
    folder = root / digest
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'configuration.txt').write_text('\n'.join(f'{k}: {v}' for k, v in description.items()) + '\n')
    return folder


def mechanisms(df):
    names = df.Mechanism.unique().tolist()
    return [m for m in ORDER if m in names] + sorted(set(names) - set(ORDER))


def save(fig, path, formats):
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(path.with_suffix('.' + fmt), dpi=300, bbox_inches='tight')
    plt.close(fig)


def summarize(df, metric, divisor, columns):
    data = df[columns + [metric]].copy()
    data[metric] /= divisor
    return data.groupby(columns, dropna=False)[metric].agg(['mean', 'std', 'count']).reset_index()


def ordered(values):
    def key(v):
        if isinstance(v, (int, float, np.number)):
            return (0, float(v))
        return (1, tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', str(v))))
    return sorted(values, key=key)


def plot_metric(df, metric, folder, formats, styles, axis=None):
    label, divisor = METRICS[metric]
    columns = ([axis] if axis else []) + ['Mechanism']
    stats = summarize(df, metric, divisor, columns)
    stats.to_csv(folder / (slug(metric) + '_statistics.csv'), index=False)
    if not stats['mean'].notna().any():
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    names = mechanisms(df)
    if axis:
        values = ordered(df[axis].dropna().unique())
        numeric = pd.api.types.is_numeric_dtype(df[axis])
        positions = np.asarray(values, dtype=float) if numeric else np.arange(len(values))
        for name in names:
            sub = stats[stats.Mechanism == name].set_index(axis).reindex(values)
            ax.errorbar(positions, sub['mean'], yerr=sub['std'].fillna(0),
                        label=name, marker=styles[name][1], color=styles[name][0], capsize=3)
        ax.set_xticks(positions, [str(v) for v in values], rotation=20 if not numeric else 0)
        ax.set_xlabel(LABELS.get(axis, axis))
        ax.legend()
    else:
        sub = stats.set_index('Mechanism').reindex(names)
        ax.bar(names, sub['mean'], yerr=sub['std'].fillna(0), capsize=3,
               color=[styles[m][0] for m in names])
    ax.set_ylabel(label)
    ax.grid(axis='y', alpha=.25)
    save(fig, folder / slug(metric), formats)


def plot_distributions(df, folder, formats, styles):
    for col, (label, divisor) in ARRAYS.items():
        if col not in df:
            continue
        names, arrays = [], []
        for name in mechanisms(df):
            values = [v / divisor for raw in df.loc[df.Mechanism == name, col]
                      for v in parse_values(raw) if np.isfinite(v)]
            if values:
                names.append(name)
                arrays.append(values)
        if not arrays:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        boxes = ax.boxplot(arrays, patch_artist=True)
        for box, name in zip(boxes['boxes'], names):
            box.set_facecolor(styles[name][0])
        ax.set_xticks(range(1, len(names)+1), names)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.25)
        save(fig, folder / slug(col), formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default=None, help='Results directory or shard.csv')
    parser.add_argument('--output', default=None)
    parser.add_argument('--formats', nargs='+', choices=['png', 'pdf', 'svg'], default=['png', 'pdf'])
    parser.add_argument('--axis', nargs='+', help='Only compare these configuration columns')
    parser.add_argument('--comparisons-only', action='store_true')
    args = parser.parse_args()
    source = Path(args.results or ('.' if Path('shard.csv').exists() else 'Results'))
    source = source / 'shard.csv' if source.is_dir() else source
    df = load_results(source)
    root = Path(args.output) if args.output else source.parent / 'Figures'
    config = [c for c in df.columns if c not in EXCLUDED]
    varying = [c for c in config if df[c].nunique() > 1]
    if args.axis:
        unknown = set(args.axis) - set(config)
        if unknown:
            parser.error(f'Unknown comparison axes: {sorted(unknown)}')
        varying = [c for c in varying if c in args.axis]
    metrics = [c for c in METRICS if c in df]
    palette = plt.get_cmap('tab10').colors
    markers = ['s', '^', 'D', 'o', 'v', 'P', 'X', '*', '<', '>']
    names = ORDER + sorted(set(mechanisms(df)) - set(ORDER))
    styles = {m: (palette[i % len(palette)], markers[i % len(markers)]) for i, m in enumerate(names)}
    if not args.comparisons_only:
        for key, group in groups(df, config):
            folder = folder_for(root / 'individual', config, key)
            for metric in metrics:
                plot_metric(group, metric, folder, args.formats, styles)
            plot_distributions(group, folder, args.formats, styles)
    for axis in varying:
        fixed = [c for c in config if c != axis]
        for key, group in groups(df, fixed):
            if group[axis].nunique() < 2:
                continue
            folder = folder_for(root / ('vs_' + slug(axis)), fixed, key)
            for metric in metrics:
                plot_metric(group, metric, folder, args.formats, styles, axis)
    print(f'Figures saved to {root}; varying parameters: {varying}')


if __name__ == '__main__':
    main()