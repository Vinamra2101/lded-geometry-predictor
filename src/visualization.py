"""Figures derive from source rows, fitted models or held-out predictions."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from .models import COLORS
from .prediction import predict_masked
from .preprocessing import (
    DATASET_COLUMNS, INPUT_LABELS, INPUTS, METRIC_LABELS,
    OUTPUT_LABELS, TARGETS,
)

# Explicit Parula-style RGB stops; no colormap dependency is required.
PARULA = [
    [0.0, 'rgb(53,42,135)'], [0.0625, 'rgb(53,67,182)'],
    [0.125, 'rgb(37,92,213)'], [0.1875, 'rgb(8,112,225)'],
    [0.25, 'rgb(2,126,222)'], [0.3125, 'rgb(5,142,213)'],
    [0.375, 'rgb(13,159,197)'], [0.4375, 'rgb(34,175,174)'],
    [0.5, 'rgb(74,187,150)'], [0.5625, 'rgb(119,191,125)'],
    [0.625, 'rgb(164,191,97)'], [0.6875, 'rgb(204,187,69)'],
    [0.75, 'rgb(233,185,47)'], [0.8125, 'rgb(252,195,40)'],
    [0.875, 'rgb(254,214,31)'], [0.9375, 'rgb(251,236,24)'],
    [1.0, 'rgb(249,251,21)'],
]


def style(fig, title=None, height=360):
    fig.update_layout(
        template='plotly_white', title=title, height=height,
        font=dict(family='Arial', size=12, color='#000000'),
        margin=dict(l=55, r=24, t=42 if title else 24, b=52),
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        legend=dict(
            orientation='h', y=1.02, yanchor='bottom', x=0,
            font=dict(family='Arial', size=11, color='#000000'),
        ),
        colorway=[
            '#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE'
        ],
        hoverlabel=dict(
            font=dict(family='Arial', size=12, color='#000000'),
            bgcolor='#FFFFFF',
        ),
    )
    axis = dict(
        showline=True, linecolor='#000000', linewidth=1,
        gridcolor='#D9D9D9', gridwidth=1, zeroline=False, ticks='outside',
        tickcolor='#000000', tickwidth=1, ticklen=4,
        tickfont=dict(family='Arial', size=11, color='#000000'),
        title_font=dict(family='Arial', size=12, color='#000000'),
        automargin=True,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font=dict(family='Arial', color='#000000'))
    colorbar_style = dict(
        tickfont=dict(family='Arial', size=11, color='#000000'),
        title_font=dict(family='Arial', size=12, color='#000000'),
        outlinewidth=0,
    )
    fig.update_layout(coloraxis_colorbar=colorbar_style)
    for trace in fig.data:
        if trace.type in ['surface', 'contour']:
            trace.colorbar.update(**colorbar_style)
    return fig


def cross_section(height, width, depth):
    if min(height, width, depth) <= 0:
        raise ValueError('Positive geometry required for a cross-section.')
    x = np.sort(np.r_[np.linspace(-width / 2, width / 2, 200), 0.0])
    top = height * np.sqrt(np.maximum(0, 1 - (2 * x / width)**2))
    bottom = -depth * np.sqrt(np.maximum(0, 1 - (2 * x / width)**2))
    fig = go.Figure()
    left, right = -width * 0.85, width * 0.85
    base = -max(width * 0.25, depth * 1.7)
    outline = dict(color='#000000', width=1)
    fig.add_trace(go.Scatter(
        x=[left, right, right, left, left], y=[0, 0, base, base, 0],
        mode='lines', fill='toself', fillcolor='#F2F2F2', line=dict(width=0),
        fillpattern=dict(shape='/', fgcolor='#A0A0A0', size=7, solidity=0.08),
        name='Substrate', hoverinfo='skip', legendrank=2,
    ))
    for profile, name, color, pattern, rank in [
        (top, 'Deposited track', '#D6D6D6', '', 0),
        (bottom, 'Penetration zone', '#B8B8B8', '\\', 1),
    ]:
        fig.add_trace(go.Scatter(
            x=x, y=profile,
            mode='lines', fill='tozeroy', fillcolor=color, line=outline,
            fillpattern=dict(
                shape=pattern, fgcolor='#555555', size=7, solidity=0.08
            ),
            name=name, hoverinfo='skip', legendrank=rank,
        ))
    fig.add_trace(go.Scatter(
        x=[left, right], y=[0, 0], mode='lines',
        line=dict(color='#000000', width=1, dash='dash'),
        name='Substrate surface', hoverinfo='skip', showlegend=False,
        legendrank=3,
    ))

    def line(x0, y0, x1, y1):
        fig.add_shape(
            type='line', x0=x0, y0=y0, x1=x1, y1=y1,
            line=dict(color='#000000', width=0.8),
        )

    def arrow(x0, y0, x1, y1, double=False):
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0, xref='x', yref='y',
            axref='x', ayref='y', text='', showarrow=True,
            arrowhead=2, startarrowhead=2 if double else 0,
            arrowside='end+start' if double else 'end',
            arrowsize=0.7, startarrowsize=0.7,
            arrowwidth=0.8, arrowcolor='#000000', standoff=0,
        )

    def label(x_position, y_position, text, anchor='center', yshift=0):
        fig.add_annotation(
            x=x_position, y=y_position, text=text, showarrow=False,
            xanchor=anchor, yshift=yshift,
            font=dict(family='Arial', size=12, color='#000000'),
        )

    line(left, 0, left, base)
    line(left, base, right, base)
    line(right, base, right, 0)

    width_level = height + width * 0.15
    for boundary in [-width / 2, width / 2]:
        line(boundary, 0, boundary, width_level + width * 0.035)
    arrow(-width / 2, width_level, width / 2, width_level, double=True)
    label(0, width_level, f'Width = {width:.3f} mm', yshift=14)

    height_axis = width * 0.98
    line(0, height, height_axis + width * 0.035, height)
    line(width / 2, 0, height_axis + width * 0.035, 0)
    arrow(height_axis, 0, height_axis, height, double=True)
    label(height_axis + width * 0.055, height / 2,
          f'Height = {height:.3f} mm', anchor='left')

    depth_axis = -width * 0.98
    line(-width / 2, 0, depth_axis - width * 0.035, 0)
    line(0, -depth, depth_axis - width * 0.035, -depth)
    line(depth_axis, -depth, depth_axis, 0)
    # External arrows remain legible without stretching the penetration span.
    arrow(depth_axis, width * 0.09, depth_axis, 0)
    arrow(depth_axis, -depth - width * 0.09, depth_axis, -depth)
    label(depth_axis - width * 0.055, -depth / 2,
          f'Penetration = {depth:.3f} mm', anchor='right')

    fig.update_layout(
        template='plotly_white', height=330,
        font=dict(family='Arial', size=12, color='#000000'),
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        margin=dict(l=8, r=8, t=8, b=35),
        legend=dict(
            orientation='h', x=0.5, xanchor='center',
            y=-0.02, yanchor='top', font_size=11, traceorder='normal',
        ),
    )
    fig.update_xaxes(
        visible=False, range=[-width * 1.95, width * 1.75],
        fixedrange=True, constrain='domain',
    )
    fig.update_yaxes(
        visible=False, scaleanchor='x', scaleratio=1, fixedrange=True,
        range=[base - width * 0.08, height + width * 0.32],
        constrain='domain',
    )
    return fig


def metric_bars(metrics, output, metric='r2'):
    fig = go.Figure()
    precision = '.4f' if metric == 'r2' else '.3f'
    for approach, name, color in [
        ('A', 'Raw inputs', '#0000FF'),
        ('B', 'Engineered features', '#D62728'),
    ]:
        selected = metrics[
            (metrics.output == output) & (metrics.approach == approach)
        ].set_index('model').loc[list(COLORS)].reset_index()
        fig.add_trace(go.Bar(
            x=selected.model, y=selected[metric], name=name,
            offsetgroup=approach, marker=dict(color=color),
            hovertemplate=(
                '%{x}<br>' + name + '<br>' + METRIC_LABELS[metric]
                + ': %{y:' + precision + '}<extra></extra>'
            ),
        ))
    fig.update_layout(barmode='group', bargap=0.22, bargroupgap=0.08)
    fig.update_xaxes(
        title='Model', tickmode='array', tickvals=list(COLORS),
        ticktext=list(COLORS), tickangle=0, tickfont_size=11,
    )
    fig.update_yaxes(title=METRIC_LABELS[metric])
    return style(fig, None, 320)


def diagnostics(predictions, output, approach, model=None):
    selected = predictions[
        (predictions.output == output) & (predictions.approach == approach)
    ]
    if model is not None:
        selected = selected[selected.model == model]
    parity = px.scatter(
        selected, x='reference_mm', y='predicted_mm', color='model',
        color_discrete_map=COLORS, hover_data=['original_row'],
        labels={
            'reference_mm': 'Reference (mm)',
            'predicted_mm': 'LOOCV prediction (mm)',
        },
    )
    lower = min(selected.reference_mm.min(), selected.predicted_mm.min())
    upper = max(selected.reference_mm.max(), selected.predicted_mm.max())
    parity.add_trace(go.Scatter(
        x=[lower, upper], y=[lower, upper], mode='lines',
        line=dict(color='#000000', dash='dash'), name='1:1', showlegend=False,
    ))
    padding = (upper - lower) * 0.07 or 0.01
    parity.update_xaxes(
        range=[lower - padding, upper + padding], constrain='domain'
    )
    parity.update_yaxes(
        scaleanchor='x', scaleratio=1,
        range=[lower - padding, upper + padding], constrain='domain',
    )
    residual = px.scatter(
        selected, x='predicted_mm', y='residual_mm', color='model',
        color_discrete_map=COLORS, hover_data=['original_row'],
        labels={
            'predicted_mm': 'LOOCV prediction (mm)',
            'residual_mm': 'Reference − prediction (mm)',
        },
    )
    residual.add_hline(y=0, line_dash='dash', line_color='#000000')
    for figure in [parity, residual]:
        figure.update_traces(
            marker=dict(size=6, color='#0000FF', symbol='circle'),
            selector=dict(mode='markers'),
        )
    if model is not None:
        parity.update_layout(showlegend=False)
        residual.update_layout(showlegend=False)
        parity.update_xaxes(title='Dataset values (mm)')
        parity.update_yaxes(title='Predicted values (mm)')
        residual.update_xaxes(title='Predicted values (mm)')
        residual.update_yaxes(title='Residual (mm)')
        for figure in [parity, residual]:
            figure.update_traces(
                marker_color='#0000FF',
                hovertemplate='%{x:.3f}, %{y:.3f}<extra></extra>',
                selector=dict(mode='markers'),
            )
        return style(parity, None, 300), style(residual, None, 300)
    return style(parity, 'LOOCV parity'), style(residual, 'LOOCV residuals')


def response_figures(
    df, model, domain, output, x_name, y_name, fixed_value, resolution=35
):
    if x_name == y_name:
        raise ValueError('Surface axes must differ.')
    geometry = OUTPUT_LABELS[output]
    fixed = next(
        parameter for parameter in INPUTS if parameter not in (x_name, y_name)
    )
    x = np.linspace(df[x_name].min(), df[x_name].max(), resolution)
    y = np.linspace(df[y_name].min(), df[y_name].max(), resolution)
    x_grid, y_grid = np.meshgrid(x, y)
    query = np.empty((x_grid.size, 3))
    for index, parameter in enumerate(INPUTS):
        if parameter == x_name:
            query[:, index] = x_grid.ravel()
        elif parameter == y_name:
            query[:, index] = y_grid.ravel()
        else:
            query[:, index] = fixed_value
    geometry_grid = predict_masked(model, query, domain).reshape(x_grid.shape)
    finite = geometry_grid[np.isfinite(geometry_grid)]
    limits = {}
    if finite.size:
        limits = dict(cmin=float(finite.min()), cmax=float(finite.max()))
    colorbar = dict(
        title=dict(text=geometry, side='right'), thickness=12, tickformat='.3f'
    )
    axes_hover = (
        INPUT_LABELS[x_name] + ': %{x:.2f}<br>'
        + INPUT_LABELS[y_name] + ': %{y:.2f}'
    )
    geometry_hover = axes_hover + '<br>' + geometry + ': %{z:.3f}'
    surface = go.Figure(go.Surface(
        x=x_grid, y=y_grid, z=geometry_grid, colorscale=PARULA,
        colorbar=colorbar, connectgaps=False, **limits, showlegend=False,
        hovertemplate=geometry_hover + '<extra></extra>',
    ))
    on_slice = np.isclose(df[fixed], fixed_value, atol=1e-6, rtol=0)
    points = df.loc[on_slice]
    surface.add_trace(go.Scatter3d(
        x=points[x_name], y=points[y_name], z=points[TARGETS[output]],
        mode='markers',
        marker=dict(
            size=4, color='#000000', line=dict(color='#FFFFFF', width=1)
        ),
        name='Dataset points',
        hovertemplate=geometry_hover + '<extra>Dataset points</extra>',
    ))
    surface.update_layout(scene=dict(
        camera=dict(
            eye=dict(x=1.8, y=1.8, z=1.5), center=dict(x=0, y=0, z=-0.3)
        ),
        domain=dict(x=[0, 0.94], y=[0, 1]),
        xaxis=dict(
            title=dict(text=INPUT_LABELS[x_name], font_size=12),
            tickfont_size=11,
        ),
        yaxis=dict(
            title=dict(text=INPUT_LABELS[y_name], font_size=12),
            tickfont_size=11,
        ),
        zaxis=dict(
            title=dict(text=geometry, font_size=12),
            tickfont_size=11, tickformat='.3f',
        ),
    ))
    contour = go.Figure(go.Contour(
        x=x, y=y, z=geometry_grid, colorscale=PARULA, colorbar=colorbar,
        zmin=limits.get('cmin'), zmax=limits.get('cmax'),
        connectgaps=False, showlegend=False,
        contours=dict(showlabels=True, labelformat='.3f'),
        hovertemplate=geometry_hover + '<extra></extra>',
    ))
    contour.add_trace(go.Scatter(
        x=points[x_name], y=points[y_name], mode='markers',
        marker=dict(
            color='#000000', size=7, line=dict(color='#FFFFFF', width=1)
        ),
        name='Dataset points',
        hovertemplate=axes_hover + '<extra>Dataset points</extra>',
    ))
    contour.update_xaxes(title=INPUT_LABELS[x_name])
    contour.update_yaxes(title=INPUT_LABELS[y_name])
    for axis in ['xaxis', 'yaxis', 'zaxis']:
        surface.layout.scene[axis].update(
            backgroundcolor='#FFFFFF', gridcolor='#D9D9D9', gridwidth=1,
            showbackground=False, showline=True, linecolor='#000000',
            linewidth=1, zeroline=False,
            tickfont=dict(family='Arial', size=11, color='#000000'),
            title_font=dict(family='Arial', size=12, color='#000000'),
        )
    for figure in [surface, contour]:
        style(figure, None, 390)
        figure.update_layout(
            showlegend=True, legend=dict(y=-0.18, yanchor='top')
        )
    return surface, contour


def sensitivity_figure(
    df, model, domain, axis, point, uncertainty=False, output=None
):
    query = np.tile(np.asarray(point, float), (100, 1))
    axis_index = INPUTS.index(axis)
    query[:, axis_index] = np.linspace(df[axis].min(), df[axis].max(), 100)
    fig = go.Figure()
    if uncertainty:
        mean, std = predict_masked(model, query, domain, True)
        fig.add_trace(go.Scatter(
            x=query[:, axis_index], y=mean - 1.96 * std,
            mode='lines', line_width=0, showlegend=False,
            hoverinfo='skip', connectgaps=False,
        ))
        fig.add_trace(go.Scatter(
            x=query[:, axis_index], y=mean + 1.96 * std,
            mode='lines', fill='tonexty', fillcolor='rgba(0,114,189,0.15)',
            line_width=0, name='Model uncertainty (±1.96σ)',
            hoverinfo='skip', connectgaps=False, legendrank=1,
        ))
    else:
        mean = predict_masked(model, query, domain)
    fig.add_trace(go.Scatter(
        x=query[:, axis_index], y=mean, mode='lines', name='Prediction',
        line=dict(color='#0000FF', width=2), connectgaps=False, legendrank=0,
        hovertemplate='%{x:.2f}<br>%{y:.3f} mm<extra>Prediction</extra>',
    ))
    fig.update_xaxes(title=INPUT_LABELS[axis])
    geometry = OUTPUT_LABELS[output] if output else 'Geometry (mm)'
    fig.update_yaxes(title=geometry, tickformat='.3f')
    fig.update_layout(showlegend=True)
    return style(fig, None)


def importance_figure(importance):
    """Render permutation results without changing their calculation."""
    importance = importance.sort_values('mae_increase_mm', ascending=False)
    importance['input'] = importance.input.map(INPUT_LABELS)
    fig = px.bar(
        importance, x='mae_increase_mm', y='input', error_x='std_mm',
        orientation='h', color_discrete_sequence=['#0072BD'],
        text='mae_increase_mm',
        labels={
            'input': 'Process parameter',
            'mae_increase_mm': 'Increase in training MAE (mm)',
        },
    )
    fig.update_yaxes(
        categoryorder='array', categoryarray=importance.input.tolist(),
        autorange='reversed',
    )
    fig.update_xaxes(tickformat='.3f')
    fig.update_traces(
        error_x=dict(color='#000000', thickness=1), textfont_color='#000000',
        insidetextfont_color='#000000', outsidetextfont_color='#000000',
        texttemplate='%{x:.3f}', textposition='inside',
        insidetextanchor='start',
        hovertemplate='%{y}<br>%{x:.3f} mm<extra></extra>',
    )
    return style(fig, None, 350)


def correlation_figure(df):
    display = df[INPUTS + list(TARGETS.values())].rename(
        columns=DATASET_COLUMNS
    )
    fig = px.imshow(
        display.corr(), zmin=-1, zmax=1, color_continuous_midpoint=0,
        color_continuous_scale=[
            [0, '#0000FF'], [0.5, '#FFFFFF'], [1, '#FF0000']
        ],
        aspect='auto',
    )
    style(fig, None, 470)
    fig.update_layout(
        coloraxis_colorbar=dict(title='Pearson r', thickness=12)
    )
    # Heatmap textfont takes one colour, so use per-cell annotations.
    correlations = display.corr()
    for row, y_label in enumerate(correlations.index):
        for column, x_label in enumerate(correlations.columns):
            value = float(correlations.iloc[row, column])
            if value >= 0:
                rgb = np.array([1.0, 1.0 - value, 1.0 - value])
            else:
                rgb = np.array([1.0 + value, 1.0 + value, 1.0])
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4
            )
            luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
            color = '#000000' if luminance > 0.179 else '#FFFFFF'
            fig.add_annotation(
                x=x_label, y=y_label, text=f'{value:.2f}', showarrow=False,
                font=dict(family='Arial', size=11, color=color),
            )
    fig.update_xaxes(tickangle=-20, title=None)
    fig.update_yaxes(title=None)
    return fig
