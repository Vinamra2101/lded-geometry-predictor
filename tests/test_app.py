"""Check controls, lazy sections and numerics against model APIs."""

import json
from io import StringIO

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.models import make_model
from src.prediction import best_rows
from src.preprocessing import INPUTS, ROOT, TARGETS, load_dataset
from src.ui import modelling_csv


def navigate(app, label):
    app.session_state['workspace'] = label
    app.run()
    assert not app.exception


def test_interactive_dashboard():
    df = load_dataset()
    winners = best_rows(pd.read_csv(ROOT / 'results/model_metrics.csv'))
    fitted = {}
    for _, winner in winners.iterrows():
        fitted[winner.output] = make_model(
            winner.model, winner.approach, winner.output
        ).fit(df[INPUTS].to_numpy(), df[TARGETS[winner.output]])
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=180).run()
    assert not app.exception
    assert (
        [t.label for t in app.tabs]
        == ['Predictor', 'Model Evaluation', 'Process Analysis', 'Dataset']
    )
    assert len(app.get('plotly_chart')) == 1
    assert not app.slider and (not app.dataframe)
    assert (
        [s.value for s in app.subheader]
        == ['Process parameters', 'Predicted geometry']
    )
    assert [c.value for c in app.caption] == ['Cross-section schematic']
    assert (
        [m.label for m in app.metric]
        == ['Height (mm)', 'Width (mm)', 'Penetration depth (mm)']
    )
    assert app.button(key='reset_inputs').label == 'Reset'
    for c, default in zip(INPUTS, [250.0, 180.0, 30.0]):
        field = app.number_input(key=c + '_number')
        assert field.value == default
        assert field.min == df[c].min() and field.max == df[c].max()
    for values in [
        (150.0, 120.0, 24.0), (300.0, 240.0, 36.0), (225.0, 180.0, 30.0)
    ]:
        for c, value in zip(INPUTS, values):
            app.number_input(key=c + '_number').set_value(value)
        app.run()
        assert not app.exception
        for output, metric in zip(TARGETS, app.metric):
            assert metric.value == f'{fitted[output].predict([values])[0]:.3f}'
    previous_geometry = app.get('plotly_chart')[0].proto.spec
    app.number_input(key='power_W_number').set_value(275.0).run()
    assert app.get('plotly_chart')[0].proto.spec != previous_geometry
    assert app.number_input(key='power_W_number').value == 275.0
    for c, value in zip(INPUTS, (150.0, 240.0, 24.0)):
        app.number_input(key=c + '_number').set_value(value)
    app.run()
    assert all((m.value == '—' for m in app.metric))
    assert (
        [e.value for e in app.error]
        == ['Input combination outside the modelled range.']
    )
    app.button(key='reset_inputs').click().run()
    assert all(
        (
            app.number_input(key=c + '_number').value == df[c].median()
            for c in INPUTS
        ),
    )
    navigate(app, 'Model Evaluation')
    assert len(app.dataframe[0].value) == 6
    assert (
        list(app.dataframe[0].value.columns)
        == ['Model', 'R²', 'MAE (mm)', 'RMSE (mm)']
    )
    assert app.dataframe[0].value['RMSE (mm)'].is_monotonic_increasing
    assert (
        [h.value for h in app.subheader]
        == [
            'Leave-one-out cross-validation',
            'Prediction accuracy',
            'Residuals',
        ]
    )
    assert (
        [c.value for c in app.caption]
        == ['32 held-out predictions per model.']
    )
    assert (
        app.selectbox(key='performance_output').options
        == ['Height', 'Width', 'Penetration depth']
    )
    assert (
        app.selectbox(key='performance_approach').options
        == ['Raw inputs', 'Engineered features']
    )
    assert app.selectbox(key='diagnostic_model').label == 'Model'
    assert not app.radio
    assert (
        app.expander[0].label == 'Feature comparison'
        and not app.expander[0].proto.expanded
    )
    assert app.get('download_button')[0].proto.label == 'Download metrics'
    previous_diagnostics = [
        chart.proto.spec for chart in app.get('plotly_chart')[:2]
    ]
    for i, name in enumerate(
        [
            'Linear Regression',
            'Polynomial Regression',
            'Random Forest',
            'SVR',
            'GPR',
            'XGBoost',
        ],
    ):
        app.selectbox(key='diagnostic_model').set_value(name)
        app.selectbox(key='performance_output').set_value(
            list(TARGETS)[i % 3],
        )
        app.selectbox(key='performance_approach').set_value(
            'A' if i % 2 else 'B',
        ).run()
        assert not app.exception and len(app.get('plotly_chart')) == 3
        actual = app.dataframe[0].value
        expected = pd.read_csv(ROOT / 'results/model_metrics.csv')
        expected = expected[
            (expected.output == list(TARGETS)[i % 3])
            & (expected.approach == ('A' if i % 2 else 'B'))
        ].sort_values(
            'rmse_mm',
        )
        assert actual['Model'].tolist() == expected.model.tolist()
        np.testing.assert_allclose(
            actual[['R²', 'MAE (mm)', 'RMSE (mm)']],
            expected[['r2', 'mae_mm', 'rmse_mm']],
            rtol=1e-12,
            atol=1e-15,
        )
        current_diagnostics = [
            chart.proto.spec for chart in app.get('plotly_chart')[:2]
        ]
        assert all(
            (
                before != after
                for before, after in zip(
                    previous_diagnostics, current_diagnostics
                )
            ),
        )
        previous_diagnostics = current_diagnostics
    for metric in ['r2', 'mae_mm', 'rmse_mm']:
        app.selectbox(key='comparison_metric').set_value(metric).run()
        assert not app.exception and len(app.get('plotly_chart')) == 3
    navigate(app, 'Process Analysis')
    baseline = app.session_state['parameters'].copy()
    assert (
        app.selectbox(key='surface_output').options
        == ['Height', 'Width', 'Penetration depth']
    )
    assert (
        app.selectbox(key='surface_approach').options
        == ['Raw inputs', 'Engineered features']
    )
    assert (
        app.radio(key='analysis_section').options
        == [
            'Response surface',
            'Sensitivity',
            'Feature importance',
            'Correlation',
        ]
    )
    assert not app.slider
    for c in INPUTS:
        app.selectbox(key='surface_x').set_value(c).run()
        assert not app.exception and len(app.get('plotly_chart')) == 2
        assert app.selectbox(key='surface_y').value != c
    for output in TARGETS:
        for approach in ['A', 'B']:
            for name in [
                'Linear Regression',
                'Polynomial Regression',
                'Random Forest',
                'SVR',
                'GPR',
                'XGBoost',
            ]:
                app.selectbox(key='surface_output').set_value(output)
                app.selectbox(key='surface_approach').set_value(approach)
                app.selectbox(key='surface_model').set_value(name)
                for section, count in [
                    ('Response surface', 2),
                    ('Sensitivity', 1),
                    ('Feature importance', 1),
                    ('Correlation', 1),
                ]:
                    app.radio(key='analysis_section').set_value(section).run()
                    assert (
                        not app.exception
                        and len(app.get('plotly_chart')) == count
                    )
                    assert app.session_state['parameters'] == baseline
    app.radio(key='analysis_section').set_value('Sensitivity').run()
    for c in INPUTS:
        app.selectbox(key='sensitivity_axis').set_value(c).run()
        assert not app.exception
        assert len(app.number_input) == 2
        for parameter in INPUTS:
            if parameter != c:
                field = app.number_input(key='sensitivity_fixed_' + parameter)
                if c == INPUTS[0]:
                    assert field.value == baseline[parameter]
                field.set_value(float(df[parameter].min()))
        app.run()
        assert not app.exception
        assert app.session_state['parameters'] == baseline
    assert [h.value for h in app.subheader] == ['Sensitivity']
    assert not app.caption
    navigate(app, 'Dataset')
    expected_columns = [
        'Laser power (W)',
        'Scan speed (mm/min)',
        'Powder feed rate (g/min)',
        'Height (mm)',
        'Width (mm)',
        'Penetration depth (mm)',
    ]
    table = app.dataframe[0].value
    assert table.shape == (32, 6) and list(table.columns) == expected_columns
    np.testing.assert_array_equal(
        table.to_numpy(),
        df[INPUTS + list(TARGETS.values())].to_numpy(),
    )
    config = json.loads(app.dataframe[0].proto.columns)
    for label in expected_columns:
        assert config[label]['type_config']['type'] == 'number'
    for label in expected_columns[3:]:
        assert config[label]['type_config']['format'] == '%.3f'
    assert not app.selectbox and (not app.code)
    assert any((m.value == '**Dataset**' for m in app.markdown))
    assert any(
        (
            t.value == '32 observations | 3 inputs | 3 outputs'
            for t in app.text
        ),
    )
    assert app.get('download_button')[0].proto.label == 'Download CSV'
    app.slider(key='filter_power_W').set_value((250.0, 300.0)).run()
    assert len(app.dataframe[0].value) == 18
    navigate(app, 'Predictor')
    assert all(
        (
            app.number_input(key=c + '_number').value == df[c].median()
            for c in INPUTS
        ),
    )


def test_modelling_csv_preserves_training_values():
    source = load_dataset()
    exported = pd.read_csv(StringIO(modelling_csv(source)))
    assert exported.shape == (32, 6)
    assert (
        list(exported.columns)
        == [
            'Laser power (W)',
            'Scan speed (mm/min)',
            'Powder feed rate (g/min)',
            'Height (mm)',
            'Width (mm)',
            'Penetration depth (mm)',
        ]
    )
    np.testing.assert_array_equal(
        exported.to_numpy(),
        source[INPUTS + list(TARGETS.values())].to_numpy(),
    )
    assert (
        exported['Height (mm)'].iloc[0] == source.height_synthetic_mm.iloc[0]
    )
    assert (
        exported['Height (mm)'].iloc[0]
        != round(source.height_synthetic_mm.iloc[0], 3)
    )
