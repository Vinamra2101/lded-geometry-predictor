"""Rebuild numeric results and standalone interactive HTML figures."""

import plotly.express as px

from src.analysis import importance_table, shap_values
from src.evaluation import evaluate, save_results
from src.prediction import DesignDomain, best_rows, predict_checked
from src.preprocessing import INPUTS, PROCESS_APPROACH, ROOT, TARGETS, load_dataset
from src.reporting import update_readme
from src.visualization import (
    correlation_figure,
    cross_section,
    diagnostics,
    metric_bars,
    response_figures,
    sensitivity_figure,
    style,
)


def main():
    df = load_dataset()
    domain = DesignDomain(df)
    metrics, predictions, models = evaluate(
        df, progress=lambda message: print(message, flush=True)
    )
    save_results(metrics, predictions)
    update_readme(metrics)
    directory = ROOT / 'results' / 'figures'
    directory.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.write_html(
            directory / (name + '.html'), include_plotlyjs='directory',
            config={
                'displaylogo': False,
                'toImageButtonOptions': {
                    'format': 'svg', 'width': 1600, 'height': 1000
                },
            },
        )

    point = df[INPUTS].median().to_numpy()
    geometry = {}
    for _, winner in best_rows(metrics).iterrows():
        model = models[(winner.approach, winner.output, winner.model)]
        geometry[winner.output] = predict_checked(model, [point], domain)[0]
    save(
        cross_section(
            geometry['Height'], geometry['Width'], geometry['Penetration']
        ),
        'cross_section',
    )
    for output in TARGETS:
        for metric in ['r2', 'mae_mm', 'rmse_mm']:
            save(metric_bars(metrics, output, metric), f'{output}_{metric}')
        for approach in [PROCESS_APPROACH]:
            parity, residual = diagnostics(predictions, output, approach)
            save(parity, f'{output}_{approach}_parity')
            save(residual, f'{output}_{approach}_residual')
            model = models[(approach, output, 'GPR')]
            surface, contour = response_figures(
                df, model, domain, output, INPUTS[0], INPUTS[1], point[2]
            )
            save(surface, f'{output}_{approach}_surface')
            save(contour, f'{output}_{approach}_contour')
            save(
                sensitivity_figure(df, model, domain, INPUTS[0], point, True),
                f'{output}_{approach}_uncertainty',
            )
            importance = importance_table(model, df, output)
            save(
                style(
                    px.bar(
                        importance, x='input', y='mae_increase_mm',
                        error_y='std_mm',
                    ),
                    'Training permutation importance',
                ),
                f'{output}_{approach}_importance',
            )
            values, baseline = shap_values(model, df, point)
            save(
                style(
                    px.bar(values, x='input', y='contribution_mm'),
                    f'SHAP · baseline {baseline:.4f} mm',
                ),
                f'{output}_{approach}_shap',
            )
    save(correlation_figure(df), 'correlation')
    print(best_rows(metrics).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
