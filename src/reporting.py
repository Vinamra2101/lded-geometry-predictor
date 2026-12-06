from .prediction import best_rows
from .preprocessing import ROOT


def performance_markdown(metrics):
    lines = [
        '| Output            | Selected model    | R²     | MAE (mm) | RMSE (mm) |',
        '| ----------------- | ----------------- | ------ | -------- | --------- |',
    ]
    winners = best_rows(metrics).set_index('output')
    for output in ['Height', 'Width', 'Penetration']:
        winner = winners.loc[output]
        lines.append(
            f'| {"Penetration depth" if output == "Penetration" else output:<17} '
            f'| {winner.model:<17} | {winner.r2:.4f} '
            f'| {winner.mae_mm:.3f}    | {winner.rmse_mm:.3f}     |'
        )
    return '\n'.join(lines)


def update_readme(metrics):
    path = ROOT / 'README.md'
    if path.exists():
        content = path.read_text()
        start = '## Model performance\n\n'
        end = '\n\nLeave-one-out cross-validation'
        if start in content and end in content:
            before = content.split(start)[0]
            after = content.split(end)[1]
            path.write_text(
                before + start + performance_markdown(metrics) + end + after
            )
