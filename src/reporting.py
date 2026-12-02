"""Refresh README performance tables from executed metrics, never constants."""

from .models import MODEL_NAMES
from .prediction import best_rows
from .preprocessing import ROOT


def performance_markdown(metrics):
    lines = [
        '| Output | Selected model | Approach | LOOCV R² | '
        'MAE (mm) | RMSE (mm) |',
        '|---|---|:---:|---:|---:|---:|',
    ]
    winners = best_rows(metrics).set_index('output')
    for output in ['Height', 'Width', 'Penetration']:
        winner = winners.loc[output]
        lines.append(
            f'| {output} | {winner.model} | {winner.approach} | '
            f'{winner.r2:.4f} | {winner.mae_mm:.5f} | {winner.rmse_mm:.5f} |'
        )
    lines += [
        '', '| Model | Approach | Height R² | Width R² | Penetration R² |',
        '|---|:---:|---:|---:|---:|',
    ]
    for name in MODEL_NAMES:
        for approach in ['A', 'B']:
            values = metrics[
                (metrics.model == name) & (metrics.approach == approach)
            ].set_index('output')
            output_scores = ' | '.join(
                f'{values.loc[output, "r2"]:.4f}'
                for output in ['Height', 'Width', 'Penetration']
            )
            lines.append(
                '| ' + name + ' | ' + approach + ' | ' + output_scores + ' |'
            )
    return '\n'.join(lines)


def update_readme(metrics):
    path = ROOT / 'README.md'
    if path.exists():
        content = path.read_text()
        start = '<!-- METRICS:START -->'
        end = '<!-- METRICS:END -->'
        if start in content and end in content:
            before = content.split(start)[0]
            after = content.split(end)[1]
            path.write_text(
                before + start + '\n' + performance_markdown(metrics)
                + '\n' + end + after
            )
