"""Scientific workspace. Run: streamlit run app.py."""

import streamlit as st

from src.analysis import importance_table
from src.evaluation import evaluate
from src.models import MODEL_NAMES
from src.prediction import DesignDomain, best_rows, predict_checked
from src.preprocessing import (
    INPUT_LABELS,
    INPUTS,
    METRIC_LABELS,
    OUTPUT_LABELS,
    OUTPUT_NAMES,
    ROOT,
    TARGETS,
    data_hash,
    load_dataset,
)
from src.ui import (
    dataset_table,
    init_parameters,
    input_panel,
    modelling_csv,
    performance_table,
    plot,
)
from src.visualization import (
    correlation_figure,
    cross_section,
    diagnostics,
    importance_figure,
    metric_bars,
    response_figures,
    sensitivity_figure,
)

st.set_page_config(
    page_title='L-DED Geometry Predictor',
    layout='wide',
    initial_sidebar_state='collapsed',
)
st.html('<style>' + (ROOT / 'assets/workspace.css').read_text() + '</style>')


@st.cache_resource(show_spinner='Fitting models and leave-one-out validation…')
def training(signature):
    """Use the source hash in the cache key to invalidate stale fits."""
    return evaluate(load_dataset())


def predictor(df, metrics, models, domain):
    parameter_column, geometry_column = st.columns([1, 3], gap='medium')
    with parameter_column, st.container(key='inputs'):
        input_panel(df)

    point = [st.session_state.parameters[parameter] for parameter in INPUTS]
    valid = bool(domain.contains([point])[0])
    winners = best_rows(metrics)
    result = {}
    with geometry_column:
        st.subheader('Predicted geometry')
        if not valid:
            st.error('Input combination outside the modelled range.')
        with st.container(key='results'):
            for column, output in zip(st.columns(3), TARGETS):
                winner = winners[winners.output == output].iloc[0]
                value = None
                if valid:
                    try:
                        model = models[(winner.approach, output, winner.model)]
                        prediction = predict_checked(model, [point], domain)
                        value = float(prediction[0])
                        result[output] = value
                    except ValueError as exc:
                        st.error(str(exc))
                with column:
                    st.metric(
                        OUTPUT_LABELS[output],
                        f'{value:.3f}' if value is not None else '—',
                    )
        if len(result) == 3:
            plot(
                cross_section(
                    result['Height'], result['Width'], result['Penetration']
                ),
                'cross',
            )
        st.caption('Cross-section schematic')


def evaluation_page(df, metrics, oof):
    output_column, feature_column, model_column = st.columns(3)
    output = output_column.selectbox(
        'Output', list(TARGETS),
        format_func=OUTPUT_NAMES.get, key='performance_output',
    )
    approach = feature_column.selectbox(
        'Features', ['A', 'B'],
        format_func=lambda value: (
            'Raw inputs' if value == 'A' else 'Engineered features'
        ),
        key='performance_approach',
    )
    model_name = model_column.selectbox(
        'Model', MODEL_NAMES, key='diagnostic_model'
    )
    st.subheader('Leave-one-out cross-validation')
    table = metrics[
        (metrics.output == output) & (metrics.approach == approach)
    ].sort_values('rmse_mm')
    performance_table(table)
    st.caption(f'{len(df)} held-out predictions per model.')
    accuracy_figure, residual_figure = diagnostics(
        oof, output, approach, model_name
    )
    accuracy_column, residual_column = st.columns(2)
    with accuracy_column:
        st.subheader('Prediction accuracy')
        plot(accuracy_figure, 'parity')
    with residual_column:
        st.subheader('Residuals')
        plot(residual_figure, 'residual')
    with st.expander('Feature comparison', expanded=False):
        metric = st.selectbox(
            'Metric', list(METRIC_LABELS),
            format_func=METRIC_LABELS.get, key='comparison_metric',
        )
        plot(metric_bars(metrics, output, metric), 'feature_comparison')
    st.download_button(
        'Download metrics', metrics.to_csv(index=False),
        'model_metrics.csv', 'text/csv', key='metrics_csv',
    )


def analysis_page(df, models, domain):
    output_column, model_column, feature_column = st.columns(3)
    output = output_column.selectbox(
        'Output', list(TARGETS),
        format_func=OUTPUT_NAMES.get, key='surface_output',
    )
    model_name = model_column.selectbox(
        'Model', MODEL_NAMES, index=4, key='surface_model'
    )
    approach = feature_column.selectbox(
        'Features', ['A', 'B'],
        format_func=lambda value: (
            'Raw inputs' if value == 'A' else 'Engineered features'
        ),
        key='surface_approach',
    )
    model = models[(approach, output, model_name)]
    section = st.radio(
        'Analysis',
        [
            'Response surface', 'Sensitivity',
            'Feature importance', 'Correlation',
        ],
        horizontal=True, key='analysis_section', label_visibility='collapsed',
    )
    point = [st.session_state.parameters[parameter] for parameter in INPUTS]
    if section == 'Response surface':
        x_column, y_column, fixed_column = st.columns(3)
        x_name = x_column.selectbox(
            'X-axis', INPUTS,
            format_func=INPUT_LABELS.get, key='surface_x',
        )
        y_name = y_column.selectbox(
            'Y-axis',
            [parameter for parameter in INPUTS if parameter != x_name],
            format_func=INPUT_LABELS.get, key='surface_y',
        )
        fixed = next(
            parameter for parameter in INPUTS
            if parameter not in [x_name, y_name]
        )
        fixed_label = INPUT_LABELS[fixed]
        fixed_value = fixed_column.number_input(
            'Fixed ' + fixed_label[0].lower() + fixed_label[1:],
            min_value=float(df[fixed].min()),
            max_value=float(df[fixed].max()),
            value=float(st.session_state.parameters[fixed]),
            step=0.1 if fixed == 'feed_g_min' else 1.0,
            key='fixed_' + fixed,
        )
        surface, contour = response_figures(
            df, model, domain, output, x_name, y_name, fixed_value
        )
        surface_column, contour_column = st.columns(2)
        with surface_column:
            st.subheader('Response surface')
            plot(surface, 'surface')
        with contour_column:
            st.subheader('Contour map')
            plot(contour, 'contour')
    elif section == 'Sensitivity':
        varying_column, first_fixed_column, second_fixed_column = st.columns(3)
        axis = varying_column.selectbox(
            'Varying parameter', INPUTS,
            format_func=INPUT_LABELS.get, key='sensitivity_axis',
        )
        fixed_parameters = [
            parameter for parameter in INPUTS if parameter != axis
        ]
        for column, parameter in zip(
            [first_fixed_column, second_fixed_column], fixed_parameters
        ):
            point[INPUTS.index(parameter)] = column.number_input(
                INPUT_LABELS[parameter],
                min_value=float(df[parameter].min()),
                max_value=float(df[parameter].max()),
                value=float(st.session_state.parameters[parameter]),
                step=0.1 if parameter == 'feed_g_min' else 1.0,
                key='sensitivity_fixed_' + parameter,
            )
        st.subheader('Sensitivity')
        plot(
            sensitivity_figure(
                df, model, domain, axis, point, model_name == 'GPR', output
            ),
            'sensitivity',
        )
    elif section == 'Feature importance':
        st.subheader('Permutation importance')
        importance = importance_table(model, df, output)
        plot(importance_figure(importance), 'importance')
        st.caption('Training data · 20 permutations')
    else:
        st.subheader('Correlation matrix')
        plot(correlation_figure(df), 'correlations')


def dataset_page(df):
    st.markdown('**Dataset**')
    st.text(f'{len(df)} observations | 3 inputs | 3 outputs')
    filtered = df.copy()
    with st.expander('Filter parameter ranges'):
        for column, parameter in zip(st.columns(3), INPUTS):
            lower, upper = column.slider(
                INPUT_LABELS[parameter],
                float(df[parameter].min()),
                float(df[parameter].max()),
                (float(df[parameter].min()), float(df[parameter].max())),
                key='filter_' + parameter,
            )
            filtered = filtered[filtered[parameter].between(lower, upper)]
    dataset_table(filtered)
    if len(filtered) != len(df):
        st.caption(f'{len(filtered)} of {len(df)} observations shown.')
    st.download_button(
        'Download CSV', modelling_csv(df),
        'modelling_dataset.csv', 'text/csv', key='source_csv',
        help='All observations and six modelling columns, '
             'with full numerical precision.',
    )
    st.caption(
        'Reconstructed reference data; '
        'not independently measured experimental results.'
    )
    with st.popover('Data provenance and limitations'):
        provenance = (ROOT / 'data/provenance.md').read_text()
        st.markdown(
            provenance.split('Further scientific qualifications', 1)[0].strip()
        )


with st.container(key='shell'):
    st.html(
        '<header class="workspace-header"><h1>L-DED Geometry Predictor</h1>'
        '<span class="material">Ti-6Al-4V | Single track</span></header>'
    )
    st.html(
        '<p class="source-note">Exploratory model | Estimated dataset '
        '<a href="https://github.com/Vinamra2101/'
        'lded-geometry-predictor/blob/codex/initial-project/'
        'data/provenance.md" target="_blank" rel="noopener noreferrer">'
        'Data and methodology</a></p>'
    )
    try:
        df = load_dataset()
        metrics, oof, models = training(data_hash())
        domain = DesignDomain(df)
        init_parameters()
    except Exception as exc:
        st.error(f'Cannot initialize project: {exc}')
        st.stop()
    tabs = st.tabs(
        ['Predictor', 'Model Evaluation', 'Process Analysis', 'Dataset'],
        key='workspace', on_change='rerun',
    )
    renderers = [
        lambda: predictor(df, metrics, models, domain),
        lambda: evaluation_page(df, metrics, oof),
        lambda: analysis_page(df, models, domain),
        lambda: dataset_page(df),
    ]
    for tab, render in zip(tabs, renderers):
        if tab.open:
            with tab:
                render()
