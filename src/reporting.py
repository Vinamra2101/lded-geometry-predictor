"""Refresh README performance tables from executed metrics, never constants."""
from .prediction import best_rows
from .preprocessing import ROOT
from .models import MODEL_NAMES


def performance_markdown(metrics):
    lines=['| Output | Selected model | Approach | LOOCV R² | MAE (mm) | RMSE (mm) |',
           '|---|---|:---:|---:|---:|---:|']
    winners=best_rows(metrics).set_index('output')
    for output in ['Height','Width','Penetration']:
        r=winners.loc[output]
        lines.append(f'| {output} | {r.model} | {r.approach} | {r.r2:.4f} | {r.mae_mm:.5f} | {r.rmse_mm:.5f} |')
    lines += ['', '| Model | Approach | Height R² | Width R² | Penetration R² |',
              '|---|:---:|---:|---:|---:|']
    for name in MODEL_NAMES:
        for approach in ['A','B']:
            values=metrics[(metrics.model==name)&(metrics.approach==approach)].set_index('output')
            lines.append('| '+name+' | '+approach+' | '+' | '.join(f'{values.loc[o,"r2"]:.4f}' for o in ['Height','Width','Penetration'])+' |')
    return '\n'.join(lines)


def update_readme(metrics):
    path=ROOT/'README.md'
    if path.exists():
        s=path.read_text();start='<!-- METRICS:START -->';end='<!-- METRICS:END -->'
        if start in s and end in s:
            before=s.split(start)[0];after=s.split(end)[1]
            path.write_text(before+start+'\n'+performance_markdown(metrics)+'\n'+end+after)
