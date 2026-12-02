"""Presentation helpers; no model or data transformations."""

from html import escape

import pandas as pd
import streamlit as st

from .preprocessing import DATASET_COLUMNS, INPUT_LABELS, INPUTS, METRIC_LABELS

PREDICTOR_DEFAULTS = {
    'power_W': 250.0, 'speed_mm_min': 180.0, 'feed_g_min': 30.0,
}
PLOT_CONFIG = {
    'displaylogo': False,
    'scrollZoom': False,
    'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
    'toImageButtonOptions': {
        'format': 'svg',
        'filename': 'lded-figure',
        'width': 1600,
        'height': 1000,
        'scale': 1,
    },
}


def plot(fig, key):
    st.plotly_chart(
        fig, key=key, width='stretch', theme=None, config=PLOT_CONFIG
    )


def init_parameters():
    if 'parameters' not in st.session_state:
        st.session_state.parameters = PREDICTOR_DEFAULTS.copy()


def sync_parameter(parameter):
    st.session_state.parameters[parameter] = st.session_state[
        parameter + '_number'
    ]


def reset_parameters():
    st.session_state.parameters = PREDICTOR_DEFAULTS.copy()
    for parameter, value in PREDICTOR_DEFAULTS.items():
        st.session_state[parameter + '_number'] = value


def input_panel(df):
    st.subheader('Process parameters')
    with st.container(key='parameter_grid'):
        for parameter in INPUTS:
            with st.container(key='parameter_' + parameter):
                lower = float(df[parameter].min())
                upper = float(df[parameter].max())
                key = parameter + '_number'
                if key not in st.session_state:
                    st.session_state[key] = st.session_state.parameters.get(
                        parameter, PREDICTOR_DEFAULTS[parameter]
                    )
                is_feed_rate = parameter == 'feed_g_min'
                st.number_input(
                    INPUT_LABELS[parameter], min_value=lower, max_value=upper,
                    step=0.1 if is_feed_rate else 1.0,
                    format='%.1f' if is_feed_rate else '%.0f',
                    key=key, on_change=sync_parameter, args=(parameter,),
                )
    st.button(
        'Reset', key='reset_inputs',
        on_click=reset_parameters, width='content',
    )


def static_table_html(display, formats, best=None):
    """Format display values without altering the underlying numerical data."""
    header = ''.join(
        f'<th scope="col">{escape(str(column))}</th>'
        for column in display.columns
    )
    rows = []
    for values in display.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(display.columns, values):
            text = (
                formats[column].format(value)
                if column in formats else str(value)
            )
            text = escape(text)
            if best is not None and column in best and value == best[column]:
                text = f'<strong>{text}</strong>'
            cells.append(f'<td>{text}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return (
        '<table class="scientific-table"><thead><tr>' + header
        + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
    )


def performance_table(table):
    display = table[['model', *METRIC_LABELS]].rename(
        columns={'model': 'Model', **METRIC_LABELS}
    )
    formats = {
        label: '{:.4f}' if metric == 'r2' else '{:.3f}'
        for metric, label in METRIC_LABELS.items()
    }
    best = {
        label: display[label].max() if metric == 'r2' else display[label].min()
        for metric, label in METRIC_LABELS.items()
    }
    st.html(static_table_html(display, formats, best))


def modelling_data(df: pd.DataFrame) -> pd.DataFrame:
    """Select and label training inputs and targets without rounding."""
    return (
        df.loc[:, list(DATASET_COLUMNS)]
        .rename(columns=DATASET_COLUMNS).copy()
    )


def modelling_csv(df: pd.DataFrame) -> str:
    return modelling_data(df).to_csv(index=False)


def dataset_table(df):
    display = modelling_data(df)
    formats = {}
    for source, label in DATASET_COLUMNS.items():
        if source.endswith('_mm'):
            formats[label] = '{:.3f}'
        elif source == 'feed_g_min':
            formats[label] = '{:.1f}'
        else:
            formats[label] = '{:.0f}'
    st.html(static_table_html(display, formats))
