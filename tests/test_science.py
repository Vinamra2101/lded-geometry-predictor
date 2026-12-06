"""Contracts for units, leakage, domain protection and executed outputs."""

from itertools import permutations
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from src.analysis import shap_values
from src.evaluation import evaluate, load_results, score
from src.feature_engineering import ProcessFeatures
from src.models import MODEL_NAMES, make_model
from src.prediction import (
    DesignDomain, best_rows, predict_checked, predict_masked,
)
from src.preprocessing import INPUTS, ROOT, TARGETS, data_hash, load_dataset
from src.reporting import performance_markdown, update_readme
from src.ui import PLOT_CONFIG
from src.visualization import (
    PARULA, correlation_figure, cross_section, diagnostics,
    metric_bars, response_figures, sensitivity_figure,
)

SOURCE_SHA = '919a8a0abb01738c05ca1ccceb47fdffcb8e281ed5f389e4efa2e2d6e1c3fc25'
TRAINING_VALUES_SHA = 'd3b463be967a04a47c7b7755a6bffff4be2490e7b4806f4b0b7ce3f38ea5f3f0'


@pytest.fixture(scope='module')
def df():
    return load_dataset()


def test_source_unchanged(df):
    assert data_hash() == SOURCE_SHA
    assert len(df) == 32
    columns = ['original_row', *INPUTS, *TARGETS.values()]
    values = df[columns].to_numpy(dtype='<f8')
    assert hashlib.sha256(values.tobytes()).hexdigest() == TRAINING_VALUES_SHA


@pytest.mark.parametrize('output', ['Height', 'Width', 'Penetration'])
def test_original_process_parameters(output):
    p, v, f = (200.0, 180.0, 30.0)
    inputs = np.array([[p, v, f]])
    value = ProcessFeatures('A', output).fit_transform(inputs)
    np.testing.assert_array_equal(value, inputs)
    assert not np.shares_memory(value, inputs)
    with pytest.raises(ValueError, match='Unknown approach'):
        ProcessFeatures('B', output).fit_transform(inputs)
    with pytest.raises(ValueError, match='positive'):
        ProcessFeatures('A', output).fit_transform([[p, 0, f]])


@pytest.mark.parametrize('name', MODEL_NAMES)
@pytest.mark.parametrize('output', list(TARGETS))
def test_fold_local_preprocessing(df, name, output):
    X = df[INPUTS].to_numpy()
    y = df[TARGETS[output]].to_numpy()
    fit = make_model(name, 'A', output).fit(X[:-1], y[:-1])
    np.testing.assert_allclose(fit.transformer_.mean_, [y[:-1].mean()])
    pipe = fit.regressor_
    transformed = pipe[:-2].transform(X[:-1])
    np.testing.assert_allclose(
        pipe['scale'].mean_,
        transformed.mean(axis=0),
    )
    # Holding the training fold fixed isolates held-out changes.
    altered_X = X.copy()
    altered_X[-1] = [1000, 1000, 1000]
    altered_y = y.copy()
    altered_y[-1] = 1000
    again = clone(fit).fit(altered_X[:-1], altered_y[:-1])
    np.testing.assert_allclose(fit.predict(X[-1:]), again.predict(X[-1:]))
    if name == 'GPR':
        assert pipe[-1].optimizer is None


def test_domain_and_nonphysical(df):
    domain = DesignDomain(df)
    X = df[INPUTS].to_numpy()
    assert domain.contains(X).all()
    # This point is inside the bounds but outside the sampled hull.
    assert not domain.contains([[150, 240, 24]])[0]
    assert not domain.contains([[301, 180, 30]])[0]
    assert not domain.contains([[np.nan, 180, 30]])[0]
    model = make_model('GPR', 'A', 'Height').fit(X, df[TARGETS['Height']])
    with pytest.raises(ValueError, match='blocked'):
        predict_checked(model, [[150, 240, 24]], domain)
    assert np.isnan(predict_masked(model, [[150, 240, 24]], domain)).all()
    for point in [X.min(axis=0), X.max(axis=0), np.median(X, axis=0)]:
        assert predict_checked(model, [point], domain)[0] > 0

    class BadModel:
        def predict(self, X):
            return np.full(len(X), -0.2)
    with pytest.raises(ValueError, match='nonphysical'):
        predict_checked(BadModel(), [np.median(X, axis=0)], domain)


def test_saved_oof_metrics(df):
    m = pd.read_csv(ROOT / 'results/model_metrics.csv')
    p = pd.read_csv(ROOT / 'results/predictions.csv')
    assert len(m) == 18 and len(p) == 18 * len(df)
    assert set(m.approach) == set(p.approach) == {'A'}
    for output in TARGETS:
        assert set(m[m.output == output].model) == set(MODEL_NAMES)
    for (a, o, n), rows in p.groupby(['approach', 'output', 'model']):
        assert rows.original_row.is_unique and len(rows) == len(df)
        expected = df.set_index('original_row').loc[
            rows.original_row, TARGETS[o]
        ].to_numpy()
        np.testing.assert_allclose(rows.reference_mm, expected)
        actual = m[
            (m.approach == a) & (m.output == o) & (m.model == n)
        ].iloc[0]
        for key, value in score(rows.reference_mm, rows.predicted_mm).items():
            assert actual[key] == pytest.approx(value)
    # Independently reproduce one saved series through sklearn.
    row = p[
        (p.approach == 'A') & (p.output == 'Width')
        & (p.model == 'Linear Regression')
    ]
    pred = cross_val_predict(
        make_model('Linear Regression', 'A', 'Width'),
        df[INPUTS].to_numpy(),
        df[TARGETS['Width']].to_numpy(),
        cv=LeaveOneOut(),
    )
    np.testing.assert_allclose(row.predicted_mm, pred)
    for _, winner in best_rows(m).iterrows():
        assert winner.rmse_mm == m[m.output == winner.output].rmse_mm.min()


def test_evaluation_reproduces_all_raw_model_series(df):
    metrics, predictions, models = evaluate(df)
    assert len(metrics) == len(models) == 18
    assert len(predictions) == 18 * len(df)
    assert set(metrics.approach) == set(predictions.approach) == {'A'}
    for output, target in TARGETS.items():
        for name in MODEL_NAMES:
            expected = cross_val_predict(
                make_model(name, 'A', output), df[INPUTS].to_numpy(),
                df[target].to_numpy(), cv=LeaveOneOut(),
            )
            rows = predictions[
                (predictions.output == output) & (predictions.model == name)
            ]
            np.testing.assert_allclose(rows.predicted_mm, expected)
            actual = metrics[
                (metrics.output == output) & (metrics.model == name)
            ].iloc[0]
            for key, value in score(df[target], expected).items():
                assert actual[key] == pytest.approx(value)
            assert models[('A', output, name)].n_features_in_ == 3
    for _, winner in best_rows(metrics).iterrows():
        assert winner.rmse_mm == metrics[
            metrics.output == winner.output
        ].rmse_mm.min()


def test_saved_results_and_readme_consistency(tmp_path, monkeypatch):
    metrics, predictions = load_results()
    pd.testing.assert_frame_equal(
        metrics, pd.read_csv(ROOT / 'results/model_metrics.csv')
    )
    pd.testing.assert_frame_equal(
        predictions, pd.read_csv(ROOT / 'results/predictions.csv')
    )
    content = (ROOT / 'README.md').read_text()
    assert performance_markdown(metrics) in content
    (tmp_path / 'README.md').write_text(content)
    monkeypatch.setattr('src.reporting.ROOT', tmp_path)
    update_readme(metrics)
    assert (tmp_path / 'README.md').read_text() == content
    metadata = json.loads((ROOT / 'results/run_metadata.json').read_text())
    metadata['data_sha256'] = 'stale'
    (tmp_path / 'run_metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='does not match'):
        load_results(tmp_path)
    metadata['data_sha256'] = data_hash()
    (tmp_path / 'run_metadata.json').write_text(json.dumps(metadata))
    metrics.assign(approach='B').to_csv(tmp_path / 'model_metrics.csv', index=False)
    predictions.to_csv(tmp_path / 'predictions.csv', index=False)
    with pytest.raises(ValueError, match='process parameters only'):
        load_results(tmp_path)


def test_geometry_and_dynamic_plots(df):
    domain = DesignDomain(df)
    X = df[INPUTS].to_numpy()
    model = make_model('GPR', 'A', 'Height').fit(X, df[TARGETS['Height']])
    mean, std = predict_masked(model, [np.median(X, axis=0)], domain, True)
    pipe = model.regressor_
    mu, sigma = pipe[-1].predict(
        pipe[:-1].transform([np.median(X, axis=0)]),
        return_std=True,
    )
    np.testing.assert_allclose(
        mean,
        mu * model.transformer_.scale_[0] + model.transformer_.mean_[0],
    )
    np.testing.assert_allclose(std, sigma * model.transformer_.scale_[0])
    assert np.all(std > 0)
    s1, c1 = response_figures(
        df,
        model,
        domain,
        'Height',
        INPUTS[0],
        INPUTS[1],
        24,
        12,
    )
    s2, c2 = response_figures(
        df,
        model,
        domain,
        'Height',
        INPUTS[0],
        INPUTS[1],
        36,
        12,
    )
    assert not np.allclose(s1.data[0].z, s2.data[0].z, equal_nan=True)
    assert not np.allclose(c1.data[0].z, c2.data[0].z, equal_nan=True)
    f = cross_section(0.4, 1.5, 0.1)
    assert f.layout.yaxis.scaleanchor == 'x' and f.layout.yaxis.scaleratio == 1
    assert max(f.data[1].y) == pytest.approx(0.4, rel=0.001)
    assert min(f.data[2].y) == pytest.approx(-0.1, rel=0.001)
    assert (
        [t.name for t in sorted(f.data, key=lambda t: t.legendrank)]
        == [
            'Deposited track',
            'Penetration zone',
            'Substrate',
            'Substrate surface',
        ]
    )
    labels = [a.text for a in f.layout.annotations if not a.showarrow]
    assert (
        labels
        == [
            'Width = 1.500 mm',
            'Height = 0.400 mm',
            'Penetration = 0.100 mm',
        ]
    )
    point = np.median(X, axis=0)
    v, base = shap_values(model, df, point)
    assert (
        base + v.contribution_mm.sum()
        == pytest.approx(model.predict([point])[0])
    )


@pytest.mark.parametrize('name', MODEL_NAMES)
@pytest.mark.parametrize('approach', ['A'])
@pytest.mark.parametrize('output', list(TARGETS))
def test_every_model_surface_and_sensitivity(df, name, approach, output):
    X = df[INPUTS].to_numpy()
    domain = DesignDomain(df)
    model = make_model(name, approach, output).fit(X, df[TARGETS[output]])
    s, c = response_figures(
        df,
        model,
        domain,
        output,
        INPUTS[0],
        INPUTS[1],
        30,
        8,
    )
    assert np.isfinite(np.asarray(s.data[0].z, float)).any()
    np.testing.assert_allclose(s.data[0].z, c.data[0].z, equal_nan=True)
    sensitivity = sensitivity_figure(
        df,
        model,
        domain,
        INPUTS[0],
        np.median(X, axis=0),
        name == 'GPR',
        output,
    )
    assert np.isfinite(np.asarray(sensitivity.data[-1].y, float)).any()


def test_evaluation_figures_preserve_held_out_values():
    predictions = pd.read_csv(ROOT / 'results/predictions.csv')
    metrics = pd.read_csv(ROOT / 'results/model_metrics.csv')
    for output, approach, model in [
        ('Height', 'A', 'Linear Regression'),
        ('Width', 'A', 'SVR'),
        ('Penetration', 'A', 'GPR'),
    ]:
        expected = predictions[
            (predictions.output == output)
            & (predictions.approach == approach)
            & (predictions.model == model)
        ]
        accuracy, residual = diagnostics(predictions, output, approach, model)
        np.testing.assert_array_equal(
            accuracy.data[0].x,
            expected.reference_mm,
        )
        np.testing.assert_array_equal(
            accuracy.data[0].y,
            expected.predicted_mm,
        )
        np.testing.assert_array_equal(
            residual.data[0].x,
            expected.predicted_mm,
        )
        np.testing.assert_array_equal(
            residual.data[0].y,
            expected.residual_mm,
        )
        assert accuracy.layout.xaxis.title.text == 'Dataset values (mm)'
        assert accuracy.layout.yaxis.title.text == 'Predicted values (mm)'
        assert residual.layout.xaxis.title.text == 'Predicted values (mm)'
        assert residual.layout.yaxis.title.text == 'Residual (mm)'
        assert (
            accuracy.layout.yaxis.scaleanchor == 'x'
            and accuracy.layout.yaxis.scaleratio == 1
        )
        np.testing.assert_array_equal(
            accuracy.data[1].x,
            accuracy.data[1].y,
        )
        assert accuracy.data[1].line.dash == 'dash'
        zero_line = residual.layout.shapes[0]
        assert zero_line.y0 == zero_line.y1 == 0
        assert residual.layout.shapes[0].line.dash == 'dash'
        assert accuracy.layout.height == residual.layout.height
        for figure in [accuracy, residual]:
            assert figure.data[0].marker.color == '#0000FF'
            assert (
                not figure.layout.showlegend
                and figure.layout.title.text is None
            )
    for metric, label in [
        ('r2', 'R²'), ('mae_mm', 'MAE (mm)'), ('rmse_mm', 'RMSE (mm)')
    ]:
        figure = metric_bars(metrics, 'Height', metric)
        assert (
            [trace.name for trace in figure.data]
            == ['Raw inputs']
        )
        assert figure.layout.xaxis.title.text == 'Model'
        assert (
            figure.layout.yaxis.title.text == label
            and figure.layout.title.text is None
        )
        for trace, approach in zip(figure.data, ['A']):
            expected = metrics[
                (metrics.output == 'Height') & (metrics.approach == approach)
            ].set_index(
                'model',
            ).loc[list(trace.x)]
            np.testing.assert_array_equal(trace.y, expected[metric])


def test_analysis_slices_and_qualification(df):
    domain = DesignDomain(df)
    model = make_model('GPR', 'A', 'Height').fit(
        df[INPUTS].to_numpy(),
        df[TARGETS['Height']],
    )
    labels = {
        'power_W': 'Laser power (W)',
        'speed_mm_min': 'Scan speed (mm/min)',
        'feed_g_min': 'Powder feed rate (g/min)',
    }
    for x, y in permutations(INPUTS, 2):
        fixed = next((c for c in INPUTS if c not in (x, y)))
        for value in [
            df[fixed].min(),
            df[fixed].median(),
            df[fixed].max(),
            float(df[fixed].min()) + 0.123,
        ]:
            surface, contour = response_figures(
                df, model, domain, 'Height', x, y, value, 8
            )
            points = df[np.isclose(df[fixed], value, atol=1e-06, rtol=0)]
            for figure in [surface, contour]:
                np.testing.assert_array_equal(figure.data[1].x, points[x])
                np.testing.assert_array_equal(figure.data[1].y, points[y])
                assert figure.data[1].name == 'Dataset points'
                assert figure.layout.title.text is None
            np.testing.assert_array_equal(
                surface.data[1].z,
                points[TARGETS['Height']],
            )
            np.testing.assert_allclose(
                surface.data[0].z,
                contour.data[0].z,
                equal_nan=True,
            )
            q = np.empty((64, 3))
            for j, c in enumerate(INPUTS):
                if c == x:
                    q[:, j] = np.asarray(surface.data[0].x).ravel()
                elif c == y:
                    q[:, j] = np.asarray(surface.data[0].y).ravel()
                else:
                    q[:, j] = value
            actual = np.asarray(surface.data[0].z).ravel()
            assert np.isnan(actual[~domain.contains(q)]).all()
            assert surface.layout.scene.xaxis.title.text == labels[x]
            assert contour.layout.yaxis.title.text == labels[y]
            assert surface.layout.height == contour.layout.height
            assert surface.data[0].cmin == contour.data[0].zmin
            assert surface.data[0].cmax == contour.data[0].zmax
    point = df[INPUTS].median().to_numpy()
    line = sensitivity_figure(
        df,
        model,
        domain,
        INPUTS[0],
        point,
        True,
        'Height',
    )
    assert (
        [t.name for t in line.data if t.showlegend is not False]
        == ['Model uncertainty (±1.96σ)', 'Prediction']
    )
    q = np.tile(point, (100, 1))
    q[:, 0] = np.linspace(df[INPUTS[0]].min(), df[INPUTS[0]].max(), 100)
    mu, sd = predict_masked(model, q, domain, True)
    np.testing.assert_allclose(line.data[-1].y, mu, equal_nan=True)
    np.testing.assert_allclose(
        line.data[0].y,
        mu - 1.96 * sd,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        line.data[1].y,
        mu + 1.96 * sd,
        equal_nan=True,
    )
    plain = sensitivity_figure(
        df,
        model,
        domain,
        INPUTS[0],
        point,
        False,
        'Height',
    )
    assert len(plain.data) == 1 and plain.data[0].name == 'Prediction'
    correlation = correlation_figure(df)
    np.testing.assert_array_equal(
        correlation.data[0].z,
        df[INPUTS + list(TARGETS.values())].corr(),
    )
    assert (
        list(correlation.data[0].x)
        == list(labels.values()) + [
            'Height (mm)', 'Width (mm)', 'Penetration depth (mm)'
        ]
    )
    assert (
        correlation.layout.coloraxis.cmin == -1
        and correlation.layout.coloraxis.cmax == 1
    )
    assert correlation.layout.coloraxis.cmid == 0
    assert correlation.layout.coloraxis.colorbar.title.text == 'Pearson r'


def test_scientific_graph_styling(df):
    domain = DesignDomain(df)
    model = make_model('GPR', 'A', 'Height').fit(
        df[INPUTS].to_numpy(),
        df[TARGETS['Height']],
    )
    section = cross_section(0.4, 1.5, 0.1)
    assert section.data[0].fillcolor == '#F2F2F2'
    assert section.data[1].fillcolor == '#D6D6D6'
    assert section.data[2].fillcolor == '#B8B8B8'
    assert (
        section.data[3].line.color == '#000000'
        and section.data[3].line.dash == 'dash'
    )
    assert all(
        (
            a.arrowcolor == '#000000'
            for a in section.layout.annotations if a.showarrow
        ),
    )
    metrics = pd.read_csv(ROOT / 'results/model_metrics.csv')
    bars = metric_bars(metrics, 'Height')
    assert [t.marker.color for t in bars.data] == ['#0000FF']
    assert all((t.marker.pattern.shape in (None, '') for t in bars.data))
    accuracy, residual = diagnostics(
        pd.read_csv(ROOT / 'results/predictions.csv'),
        'Height',
        'A',
        'GPR',
    )
    for fig in [accuracy, residual]:
        assert fig.data[0].marker.color == '#0000FF'
        assert (
            fig.data[0].marker.size == 6
            and fig.data[0].marker.symbol == 'circle'
        )
    assert accuracy.data[1].line.color == '#000000'
    assert residual.layout.shapes[0].line.color == '#000000'
    surface, contour = response_figures(
        df,
        model,
        domain,
        'Height',
        INPUTS[0],
        INPUTS[1],
        30,
        8,
    )
    for figure in [surface, contour]:
        assert (
            list(figure.data[0].colorscale)
            == [tuple(stop) for stop in PARULA]
        )
        assert figure.data[1].marker.color == '#000000'
        assert figure.data[1].marker.line.color == '#FFFFFF'
    line = sensitivity_figure(
        df,
        model,
        domain,
        INPUTS[0],
        df[INPUTS].median().to_numpy(),
        True,
        'Height',
    )
    assert (
        line.data[-1].line.color == '#0000FF'
        and line.data[-1].line.width == 2
    )
    assert line.data[-1].mode == 'lines' and line.data[-1].connectgaps is False
    assert line.data[1].fillcolor == 'rgba(0,114,189,0.15)'
    correlation = correlation_figure(df)
    assert (
        correlation.layout.coloraxis.colorscale
        == ((0, '#0000FF'), (0.5, '#FFFFFF'), (1, '#FF0000'))
    )
    assert len(correlation.layout.annotations) == 36
    expected = df[INPUTS + list(TARGETS.values())].corr().to_numpy().ravel()
    assert (
        [a.text for a in correlation.layout.annotations]
        == [f'{v:.2f}' for v in expected]
    )
    for value, annotation in zip(expected, correlation.layout.annotations):
        if value >= 0:
            rgb = np.array([1.0, 1.0 - value, 1.0 - value])
        else:
            rgb = np.array([1.0 + value, 1.0 + value, 1.0])
        linear = np.where(
            rgb <= 0.04045,
            rgb / 12.92,
            ((rgb + 0.055) / 1.055) ** 2.4,
        )
        luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
        black_contrast = (luminance + 0.05) / 0.05
        white_contrast = 1.05 / (luminance + 0.05)
        assert (
            annotation.font.color
            == ('#000000' if black_contrast >= white_contrast else '#FFFFFF')
        )
    for figure in [
        section,
        bars,
        accuracy,
        residual,
        surface,
        contour,
        line,
        correlation,
    ]:
        assert (
            figure.layout.paper_bgcolor
            == figure.layout.plot_bgcolor
            == '#FFFFFF'
        )
        assert (
            figure.layout.font.family == 'Arial'
            and figure.layout.font.color == '#000000'
        )
        for axis in [figure.layout.xaxis, figure.layout.yaxis]:
            if figure is section:
                assert axis.visible is False
                continue
            assert axis.linecolor == '#000000' and axis.tickfont.size == 11
            if axis.title.text is not None:
                assert axis.title.font.size == 12
    assert PLOT_CONFIG['displaylogo'] is False
    assert PLOT_CONFIG['displayModeBar'] is False


@pytest.mark.parametrize('height,width,depth', [
    (0.15949, 1.18944, 0.0377), (0.2892, 1.5985, 0.085),
    (0.8, 2.2, 0.18),
])
def test_engineering_dimensions(height, width, depth):
    figure = cross_section(height, width, depth)
    assert max(figure.data[1].y) == height
    assert min(figure.data[2].y) == -depth
    assert set(figure.data[3].y) == {0}
    arrows = [a for a in figure.layout.annotations if a.showarrow]
    assert (arrows[0].ax, arrows[0].x) == (-width / 2, width / 2)
    assert (arrows[1].ay, arrows[1].y) == (0, height)
    assert arrows[2].y == 0 and arrows[3].y == -depth
    assert figure.data[0].fillpattern.shape == '/'
    assert figure.data[2].fillpattern.shape == '\\'
    assert [trace.name for trace in sorted(
        figure.data, key=lambda trace: trace.legendrank or 0
    ) if trace.showlegend is not False] == [
        'Deposited track', 'Penetration zone', 'Substrate'
    ]
    assert all(annotation.bgcolor is None
               for annotation in figure.layout.annotations)
