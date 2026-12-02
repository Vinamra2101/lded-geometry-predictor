"""All figures derive from source rows, fitted models or held-out predictions."""
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from .models import COLORS
from .preprocessing import INPUTS, LABELS, TARGETS
from .prediction import predict_masked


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
    fig.update_layout(template='plotly_white',title=title,height=height,
        font=dict(family='Arial',size=12,color='#000000'),
        margin=dict(l=55,r=24,t=42 if title else 24,b=52),
        paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',
        legend=dict(orientation='h',y=1.02,yanchor='bottom',x=0,
                    font=dict(family='Arial',size=11,color='#000000')),
        colorway=['#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE'],
        hoverlabel=dict(font=dict(family='Arial',size=12,color='#000000'),bgcolor='#FFFFFF'))
    axis=dict(showline=True,linecolor='#000000',linewidth=1,
        gridcolor='#D9D9D9',gridwidth=1,zeroline=False,ticks='outside',
        tickcolor='#000000',tickwidth=1,ticklen=4,
        tickfont=dict(family='Arial',size=11,color='#000000'),
        title_font=dict(family='Arial',size=12,color='#000000'),automargin=True)
    fig.update_xaxes(**axis);fig.update_yaxes(**axis)
    fig.update_annotations(font=dict(family='Arial',color='#000000'))
    fig.update_layout(coloraxis_colorbar=dict(
        tickfont=dict(family='Arial',size=11,color='#000000'),
        title_font=dict(family='Arial',size=12,color='#000000'),outlinewidth=0))
    for trace in fig.data:
        if trace.type in ['surface','contour']:
            trace.colorbar.update(tickfont=dict(family='Arial',size=11,color='#000000'),
                title_font=dict(family='Arial',size=12,color='#000000'),outlinewidth=0)
    return fig


def cross_section(height, width, depth):
    if min(height, width, depth) <= 0:
        raise ValueError('Positive geometry required for a cross-section.')
    x = np.linspace(-width/2, width/2, 200)
    top = height * np.sqrt(np.maximum(0, 1-(2*x/width)**2))
    bottom = -depth * np.sqrt(np.maximum(0, 1-(2*x/width)**2))
    fig = go.Figure()
    left, right, base = -width*.85, width*.85, -max(width*.25, depth*1.7)
    fig.add_trace(go.Scatter(x=[left,right,right,left,left], y=[0,0,base,base,0],
        mode='lines', fill='toself', fillcolor='#D3D3D3', line_color='#000000', name='Substrate', hoverinfo='skip'))
    for y, name, color in [(top, 'Deposited track', '#0072BD'), (bottom, 'Penetration zone', '#D95319')]:
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[y, np.zeros(len(x))],
            mode='lines', fill='toself', fillcolor=color, line_color=color, name=name,
            hovertemplate='x %{x:.3f} mm<br>z %{y:.3f} mm<extra>'+name+'</extra>'))
    dims = [(-width/2,height+width*.12,width/2,height+width*.12,f'Width {width:.3f} mm'),
            (width*.66,0,width*.66,height,f'Height<br>{height:.3f} mm'),
            (-width*.66,-depth,-width*.66,0,f'Penetration<br>{depth:.3f} mm')]
    for x0,y0,x1,y1,label in dims:
        fig.add_annotation(x=x1,y=y1,ax=x0,ay=y0,xref='x',yref='y',axref='x',ayref='y',
            showarrow=True,arrowhead=2,startarrowhead=2,arrowside='end+start',arrowcolor='#000000')
        fig.add_annotation(x=(x0+x1)/2,y=(y0+y1)/2,text=label,showarrow=False,
                           yshift=13 if y0==y1 else (0 if x0>0 else -25), xshift=20 if x0==x1 and x0>0 else 0,
                           bgcolor='rgba(255,255,255,0.85)',font_size=11)
    fig.update_xaxes(title='Transverse position (mm)', range=[-width*1.25,width*1.25])
    fig.update_yaxes(title='Vertical position (mm)', scaleanchor='x', scaleratio=1,
                     range=[base*1.3,height+width*.3])
    fig.add_trace(go.Scatter(x=[left,right],y=[0,0],mode='lines',line=dict(color='#000000',width=1,dash='dash'),name='Substrate surface',hoverinfo='skip'))
    ranks={'Deposited track':0,'Substrate':1,'Penetration zone':2,'Substrate surface':3}
    for trace in fig.data:
        trace.legendrank=ranks[trace.name]
    style(fig,None,345)
    fig.update_layout(legend=dict(font_size=10),margin=dict(l=48,r=15,t=32,b=42))
    return fig


def metric_bars(metrics, output, metric='r2'):
    fig = go.Figure()
    labels={'r2':'R²','mae_mm':'MAE (mm)','rmse_mm':'RMSE (mm)'}
    precision='.4f' if metric=='r2' else '.3f'
    for approach,name,color in [('A','Raw inputs','#0000FF'),('B','Engineered features','#D62728')]:
        d = metrics[(metrics.output==output)&(metrics.approach==approach)].set_index('model').loc[list(COLORS)].reset_index()
        fig.add_trace(go.Bar(x=d.model,y=d[metric],name=name,offsetgroup=approach,
            marker=dict(color=color),
            hovertemplate='%{x}<br>'+name+'<br>'+labels[metric]+': %{y:'+precision+'}<extra></extra>'))
    fig.update_layout(barmode='group',bargap=.22,bargroupgap=.08)
    fig.update_xaxes(title='Model',tickmode='array',tickvals=list(COLORS),
                     ticktext=list(COLORS),tickangle=0,tickfont_size=11)
    fig.update_yaxes(title=labels[metric])
    return style(fig,None,320)


def diagnostics(predictions, output, approach, model=None):
    d=predictions[(predictions.output==output)&(predictions.approach==approach)]
    if model is not None:
        d=d[d.model==model]
    parity=px.scatter(d,x='reference_mm',y='predicted_mm',color='model',color_discrete_map=COLORS,
        hover_data=['original_row'],labels={'reference_mm':'Reference (mm)','predicted_mm':'LOOCV prediction (mm)'})
    lo=min(d.reference_mm.min(),d.predicted_mm.min()); hi=max(d.reference_mm.max(),d.predicted_mm.max())
    parity.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',line=dict(color='#000000',dash='dash'),
                               name='1:1',showlegend=False))
    pad=(hi-lo)*.07 or .01
    parity.update_xaxes(range=[lo-pad,hi+pad],constrain='domain')
    parity.update_yaxes(scaleanchor='x',scaleratio=1,range=[lo-pad,hi+pad],constrain='domain')
    residual=px.scatter(d,x='predicted_mm',y='residual_mm',color='model',color_discrete_map=COLORS,
        hover_data=['original_row'],labels={'predicted_mm':'LOOCV prediction (mm)','residual_mm':'Reference − prediction (mm)'})
    residual.add_hline(y=0,line_dash='dash',line_color='#000000')
    parity.update_traces(marker=dict(size=6,color='#0000FF',symbol='circle'),selector=dict(mode='markers'))
    residual.update_traces(marker=dict(size=6,color='#0000FF',symbol='circle'),selector=dict(mode='markers'))
    if model is not None:
        parity.update_layout(showlegend=False);residual.update_layout(showlegend=False)
        parity.update_xaxes(title='Dataset values (mm)');parity.update_yaxes(title='Predicted values (mm)')
        residual.update_xaxes(title='Predicted values (mm)');residual.update_yaxes(title='Residual (mm)')
        for figure in [parity,residual]:
            figure.update_traces(marker_color='#0000FF',hovertemplate='%{x:.3f}, %{y:.3f}<extra></extra>',selector=dict(mode='markers'))
        return style(parity,None,300),style(residual,None,300)
    return style(parity,'LOOCV parity'),style(residual,'LOOCV residuals')


def response_figures(df, model, domain, output, x_name, y_name, fixed_value, resolution=35):
    if x_name==y_name:
        raise ValueError('Surface axes must differ.')
    labels={'power_W':'Laser power (W)','speed_mm_min':'Scan speed (mm/min)','feed_g_min':'Powder feed rate (g/min)'}
    geometry=('Penetration depth' if output=='Penetration' else output)+' (mm)'
    fixed=next(c for c in INPUTS if c not in (x_name,y_name))
    x=np.linspace(df[x_name].min(),df[x_name].max(),resolution)
    y=np.linspace(df[y_name].min(),df[y_name].max(),resolution)
    xx,yy=np.meshgrid(x,y)
    query=np.empty((xx.size,3))
    for j,c in enumerate(INPUTS):
        query[:,j] = xx.ravel() if c==x_name else yy.ravel() if c==y_name else fixed_value
    zz=predict_masked(model,query,domain).reshape(xx.shape)
    finite=zz[np.isfinite(zz)]
    limits=dict(cmin=float(finite.min()),cmax=float(finite.max())) if finite.size else {}
    colorbar=dict(title=dict(text=geometry,side='right'),thickness=12,tickformat='.3f')
    surface=go.Figure(go.Surface(x=xx,y=yy,z=zz,colorscale=PARULA,colorbar=colorbar,
        connectgaps=False,**limits,showlegend=False,
        hovertemplate=labels[x_name]+': %{x:.2f}<br>'+labels[y_name]+': %{y:.2f}<br>'+geometry+': %{z:.3f}<extra></extra>'))
    on_slice=np.isclose(df[fixed],fixed_value,atol=1e-6,rtol=0)
    points=df.loc[on_slice]
    surface.add_trace(go.Scatter3d(x=points[x_name],y=points[y_name],z=points[TARGETS[output]],mode='markers',
        marker=dict(size=4,color='#000000',line=dict(color='#FFFFFF',width=1)),name='Dataset points',
        hovertemplate=labels[x_name]+': %{x:.2f}<br>'+labels[y_name]+': %{y:.2f}<br>'+geometry+': %{z:.3f}<extra>Dataset points</extra>'))
    surface.update_layout(scene=dict(camera=dict(eye=dict(x=1.8,y=1.8,z=1.5),center=dict(x=0,y=0,z=-.3)),domain=dict(x=[0,.94],y=[0,1]),
        xaxis=dict(title=dict(text=labels[x_name],font_size=12),tickfont_size=11),
        yaxis=dict(title=dict(text=labels[y_name],font_size=12),tickfont_size=11),
        zaxis=dict(title=dict(text=geometry,font_size=12),tickfont_size=11,tickformat='.3f')))
    contour=go.Figure(go.Contour(x=x,y=y,z=zz,colorscale=PARULA,colorbar=colorbar,
        zmin=limits.get('cmin'),zmax=limits.get('cmax'),connectgaps=False,showlegend=False,
        contours=dict(showlabels=True,labelformat='.3f'),
        hovertemplate=labels[x_name]+': %{x:.2f}<br>'+labels[y_name]+': %{y:.2f}<br>'+geometry+': %{z:.3f}<extra></extra>'))
    contour.add_trace(go.Scatter(x=points[x_name],y=points[y_name],mode='markers',
        marker=dict(color='#000000',size=7,line=dict(color='#FFFFFF',width=1)),name='Dataset points',
        hovertemplate=labels[x_name]+': %{x:.2f}<br>'+labels[y_name]+': %{y:.2f}<extra>Dataset points</extra>'))
    contour.update_xaxes(title=labels[x_name]); contour.update_yaxes(title=labels[y_name])
    for axis in ['xaxis','yaxis','zaxis']:
        surface.layout.scene[axis].update(backgroundcolor='#FFFFFF',gridcolor='#D9D9D9',gridwidth=1,showbackground=False,
            showline=True,linecolor='#000000',linewidth=1,zeroline=False,
            tickfont=dict(family='Arial',size=11,color='#000000'),
            title_font=dict(family='Arial',size=12,color='#000000'))
    for figure in [surface,contour]:
        style(figure,None,390)
        figure.update_layout(showlegend=True,legend=dict(y=-.18,yanchor='top'))
    return surface,contour


def sensitivity_figure(df, model, domain, axis, point, uncertainty=False, output=None):
    q=np.tile(np.asarray(point,float),(100,1))
    j=INPUTS.index(axis)
    q[:,j]=np.linspace(df[axis].min(),df[axis].max(),100)
    fig=go.Figure()
    if uncertainty:
        mu,sd=predict_masked(model,q,domain,True)
        fig.add_trace(go.Scatter(x=q[:,j],y=mu-1.96*sd,mode='lines',line_width=0,
            showlegend=False,hoverinfo='skip',connectgaps=False))
        fig.add_trace(go.Scatter(x=q[:,j],y=mu+1.96*sd,mode='lines',fill='tonexty',
            fillcolor='rgba(0,114,189,0.15)',line_width=0,
            name='Model uncertainty (±1.96σ)',hoverinfo='skip',connectgaps=False,legendrank=1))
    else:
        mu=predict_masked(model,q,domain)
    fig.add_trace(go.Scatter(x=q[:,j],y=mu,mode='lines',name='Prediction',line=dict(color='#0000FF',width=2),
        connectgaps=False,legendrank=0,hovertemplate='%{x:.2f}<br>%{y:.3f} mm<extra>Prediction</extra>'))
    labels={'power_W':'Laser power (W)','speed_mm_min':'Scan speed (mm/min)','feed_g_min':'Powder feed rate (g/min)'}
    fig.update_xaxes(title=labels[axis])
    geometry=('Penetration depth' if output=='Penetration' else output)+' (mm)' if output else 'Geometry (mm)'
    fig.update_yaxes(title=geometry,tickformat='.3f')
    fig.update_layout(showlegend=True)
    return style(fig,None)


def correlation_figure(df):
    labels={'power_W':'Laser power (W)','speed_mm_min':'Scan speed (mm/min)',
        'feed_g_min':'Powder feed rate (g/min)','height_synthetic_mm':'Height (mm)',
        'width_synthetic_mm':'Width (mm)','depth_synthetic_mm':'Penetration depth (mm)'}
    d=df[INPUTS+list(TARGETS.values())].rename(columns=labels)
    fig=px.imshow(d.corr(),zmin=-1,zmax=1,color_continuous_midpoint=0,
        color_continuous_scale=[[0,'#0000FF'],[.5,'#FFFFFF'],[1,'#FF0000']],aspect='auto')
    style(fig,None,470)
    fig.update_layout(coloraxis_colorbar=dict(title='Pearson r',thickness=12))
    # Use per-cell annotation colours because Heatmap textfont accepts one colour.
    correlations=d.corr()
    for row,y in enumerate(correlations.index):
        for col,x in enumerate(correlations.columns):
            value=float(correlations.iloc[row,col])
            rgb=np.array([1.,1.-value,1.-value]) if value>=0 else np.array([1.+value,1.+value,1.])
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            luminance=float(linear @ np.array([.2126,.7152,.0722]))
            color='#000000' if luminance>.179 else '#FFFFFF'
            fig.add_annotation(x=x,y=y,text=f'{value:.2f}',showarrow=False,
                font=dict(family='Arial',size=11,color=color))
    fig.update_xaxes(tickangle=-20,title=None)
    fig.update_yaxes(title=None)
    return fig
