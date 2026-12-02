"""Presentation helpers; no model or data transformations."""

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
        on_click=reset_parameters, width='stretch',
    )


def performance_table(table):
    display = table[['model', *METRIC_LABELS]].rename(
        columns={'model': 'Model', **METRIC_LABELS}
    )

    def emphasize(column):
        if column.name == 'Model':
            return [''] * len(column)
        best = column.max() if column.name == 'R²' else column.min()
        return [
            (
                'background-color: #F0F1F2; font-weight: 600'
                if value == best else ''
            )
            for value in column
        ]

    formats = {
        label: '{:.4f}' if metric == 'r2' else '{:.3f}'
        for metric, label in METRIC_LABELS.items()
    }
    styled = display.style.apply(emphasize).format(formats)
    st.dataframe(
        styled, hide_index=True, width='stretch', row_height=28, height=215
    )


def modelling_data(df: pd.DataFrame) -> pd.DataFrame:
    """Select and label training inputs and targets without rounding."""
    return (
        df.loc[:, list(DATASET_COLUMNS)]
        .rename(columns=DATASET_COLUMNS).copy()
    )


def modelling_csv(df: pd.DataFrame) -> str:
    return modelling_data(df).to_csv(index=False)


def dataset_table(df, key='source_table'):
    display = modelling_data(df)
    config = {}
    for source, label in DATASET_COLUMNS.items():
        if source.endswith('_mm'):
            number_format = '%.3f'
        elif source == 'feed_g_min':
            number_format = '%.1f'
        else:
            number_format = '%.0f'
        config[label] = st.column_config.NumberColumn(
            label, format=number_format
        )
    st.dataframe(
        display, hide_index=True, width='stretch', height=430, row_height=28,
        column_config=config, key=key,
    )
