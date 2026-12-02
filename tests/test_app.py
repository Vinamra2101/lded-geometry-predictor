"""Check controls, lazy sections and numerics against model APIs."""

from html.parser import HTMLParser
from io import StringIO

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.models import make_model
from src.prediction import best_rows
from src.preprocessing import INPUTS, ROOT, TARGETS, load_dataset
from src.ui import modelling_csv


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.headers = []
        self.rows = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        if tag in ['th', 'td']:
            self.cell = tag
            self.text = ''

    def handle_data(self, text):
        if self.cell:
            self.text += text

    def handle_endtag(self, tag):
        if tag == self.cell:
            if tag == 'th':
                self.headers.append(self.text)
            else:
                self.row.append(self.text)
            self.cell = None
        if tag == 'tr' and self.row:
            self.rows.append(self.row)


def rendered_table(app):
    assert not app.dataframe
    parser = TableParser()
    html = next(element.proto.body for element in app.get('html')
                if '<table class="scientific-table"' in element.proto.body)
    parser.feed(html)
    return parser.headers, parser.rows, html


def navigate(app, label):
    app.session_state['workspace'] = label
    app.run()
    assert not app.exception


def test_interactive_dashboard():
    df = load_dataset()
    winners = best_rows(pd.read_csv(ROOT / 'results/model_metrics.csv').query(
        "approach == 'A'"
    ))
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
    headings, rows, html = rendered_table(app)
    assert len(rows) == 6
    assert headings == ['Model', 'R²', 'MAE (mm)', 'RMSE (mm)']
    assert '<h3 class="table-heading">Model performance</h3>' in ''.join(
        element.proto.body for element in app.get('html')
    )
    assert html.count('<strong>') == 3
    assert (
        [h.value for h in app.subheader]
        == [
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
    assert [control.label for control in app.selectbox] == ['Output', 'Model']
    assert not app.radio and not app.expander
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
        app.run()
        assert not app.exception and len(app.get('plotly_chart')) == 2
        headings, actual, html = rendered_table(app)
        expected = pd.read_csv(ROOT / 'results/model_metrics.csv')
        expected = expected[
            (expected.output == list(TARGETS)[i % 3])
            & (expected.approach == 'A')
        ].sort_values(
            'rmse_mm',
        )
        expected_rows = [
            [row.model, f'{row.r2:.4f}', f'{row.mae_mm:.3f}',
             f'{row.rmse_mm:.3f}']
            for row in expected.itertuples()
        ]
        assert actual == expected_rows
        current_diagnostics = [
            chart.proto.spec for chart in app.get('plotly_chart')[:2]
        ]
        if i > 0:
            assert all(
                (
                    before != after
                    for before, after in zip(
                        previous_diagnostics, current_diagnostics
                    )
                ),
            )
        previous_diagnostics = current_diagnostics
    navigate(app, 'Process Analysis')
    baseline = app.session_state['parameters'].copy()
    assert (
        app.selectbox(key='surface_output').options
        == ['Height', 'Width', 'Penetration depth']
    )
    assert not any(control.label == 'Features' for control in app.selectbox)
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
        for name in [
            'Linear Regression',
            'Polynomial Regression',
            'Random Forest',
            'SVR',
            'GPR',
            'XGBoost',
        ]:
            app.selectbox(key='surface_output').set_value(output)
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
    headings, rows, html = rendered_table(app)
    assert headings == expected_columns and len(rows) == 32
    expected_rows = [
        [f'{row.power_W:.0f}', f'{row.speed_mm_min:.0f}',
         f'{row.feed_g_min:.1f}', f'{row.height_synthetic_mm:.3f}',
         f'{row.width_synthetic_mm:.3f}', f'{row.depth_synthetic_mm:.3f}']
        for row in df.itertuples()
    ]
    assert rows == expected_rows
    assert '<strong>' not in html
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
    assert len(rendered_table(app)[1]) == 18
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
