"""Scientific workspace. Run: streamlit run app.py."""
import plotly.express as px
import streamlit as st
from src.preprocessing import load_dataset, INPUTS, TARGETS, data_hash, ROOT
from src.models import MODEL_NAMES
from src.evaluation import evaluate
from src.prediction import DesignDomain, best_rows, predict_checked
from src.visualization import (cross_section, metric_bars, diagnostics, response_figures,
                               sensitivity_figure, correlation_figure, style)
from src.analysis import importance_table, shap_values
from src.ui import (INPUT_LABELS, modelling_csv, plot, init_parameters, input_panel, performance_table, dataset_table)

st.set_page_config(page_title='L-DED Geometry Predictor',layout='wide',initial_sidebar_state='collapsed')
st.html('<style>'+ (ROOT/'assets/workspace.css').read_text() +'</style>')

@st.cache_resource(show_spinner='Fitting models and leave-one-out validation…')
def training(signature):
    return evaluate(load_dataset())


def predictor(df,metrics,models,domain):
    left,right=st.columns([1,3],gap='medium')
    with left,st.container(key='inputs'):
        input_panel(df)
    point=[st.session_state.parameters[c] for c in INPUTS]
    valid=bool(domain.contains([point])[0])
    winners=best_rows(metrics)
    result={}
    with right:
        st.subheader('Predicted geometry')
        if not valid:
            st.error('Input combination outside the modelled range.')
        with st.container(key='results'):
            for col,output in zip(st.columns(3),TARGETS):
                row=winners[winners.output==output].iloc[0]
                value=None
                if valid:
                    try:
                        value=float(predict_checked(models[(row.approach,output,row.model)],[point],domain)[0])
                        result[output]=value
                    except ValueError as exc:
                        st.error(str(exc))
                with col:
                    st.metric(('Penetration depth' if output=='Penetration' else output)+' (mm)',f'{value:.3f}' if value is not None else '—')
        if len(result)==3:
            plot(cross_section(result['Height'],result['Width'],result['Penetration']),'cross')
        st.caption('Cross-section schematic')


def evaluation_page(df,metrics,oof):
    a,b,c=st.columns(3)
    output=a.selectbox('Output',list(TARGETS),format_func=lambda value:'Penetration depth' if value=='Penetration' else value,key='performance_output')
    approach=b.selectbox('Features',['A','B'],format_func=lambda value:'Raw inputs' if value=='A' else 'Engineered features',key='performance_approach')
    name=c.selectbox('Model',MODEL_NAMES,key='diagnostic_model')
    st.subheader('Leave-one-out cross-validation')
    table=metrics[(metrics.output==output)&(metrics.approach==approach)].sort_values('rmse_mm')
    performance_table(table)
    st.caption(f'{len(df)} held-out predictions per model.')
    p,r=diagnostics(oof,output,approach,name)
    a,b=st.columns(2)
    with a: st.subheader('Prediction accuracy');plot(p,'parity')
    with b: st.subheader('Residuals');plot(r,'residual')
    with st.expander('Feature comparison',expanded=False):
        metric=st.selectbox('Metric',['r2','mae_mm','rmse_mm'],format_func={'r2':'R²','mae_mm':'MAE (mm)','rmse_mm':'RMSE (mm)'}.get,key='comparison_metric')
        plot(metric_bars(metrics,output,metric),'feature_comparison')
    st.download_button('Download metrics',metrics.to_csv(index=False),'model_metrics.csv','text/csv',key='metrics_csv')


def analysis_page(df,models,domain):
    a,b,c=st.columns(3)
    output=a.selectbox('Output',list(TARGETS),format_func=lambda value:'Penetration depth' if value=='Penetration' else value,key='surface_output')
    name=b.selectbox('Model',MODEL_NAMES,index=4,key='surface_model')
    approach=c.selectbox('Features',['A','B'],format_func=lambda value:'Raw inputs' if value=='A' else 'Engineered features',key='surface_approach')
    model=models[(approach,output,name)]
    section=st.radio('Analysis',['Response surface','Sensitivity','Feature importance','Correlation'],horizontal=True,key='analysis_section',label_visibility='collapsed')
    point=[st.session_state.parameters[c] for c in INPUTS]
    if section=='Response surface':
        a,b,c=st.columns(3)
        x_name=a.selectbox('X-axis',INPUTS,format_func=INPUT_LABELS.get,key='surface_x')
        y_name=b.selectbox('Y-axis',[v for v in INPUTS if v!=x_name],format_func=INPUT_LABELS.get,key='surface_y')
        fixed=next(v for v in INPUTS if v not in [x_name,y_name])
        fixed_value=c.number_input('Fixed '+INPUT_LABELS[fixed][0].lower()+INPUT_LABELS[fixed][1:],
            min_value=float(df[fixed].min()),max_value=float(df[fixed].max()),
            value=float(st.session_state.parameters[fixed]),step=.1 if fixed=='feed_g_min' else 1.,
            key='fixed_'+fixed)
        surface,contour=response_figures(df,model,domain,output,x_name,y_name,fixed_value)
        a,b=st.columns(2)
        with a: st.subheader('Response surface');plot(surface,'surface')
        with b: st.subheader('Contour map');plot(contour,'contour')
    elif section=='Sensitivity':
        a,b,c=st.columns(3)
        axis=a.selectbox('Varying parameter',INPUTS,format_func=INPUT_LABELS.get,key='sensitivity_axis')
        for column,parameter in zip([b,c],[v for v in INPUTS if v!=axis]):
            point[INPUTS.index(parameter)]=column.number_input(INPUT_LABELS[parameter],
                min_value=float(df[parameter].min()),max_value=float(df[parameter].max()),
                value=float(st.session_state.parameters[parameter]),step=.1 if parameter=='feed_g_min' else 1.,
                key='sensitivity_fixed_'+parameter)
        st.subheader('Sensitivity')
        plot(sensitivity_figure(df,model,domain,axis,point,name=='GPR',output),'sensitivity')
    elif section=='Feature importance':
        st.subheader('Permutation importance')
        imp=importance_table(model,df,output).sort_values('mae_increase_mm',ascending=False)
        imp['input']=imp.input.map(INPUT_LABELS)
        fig=px.bar(imp,x='mae_increase_mm',y='input',error_x='std_mm',orientation='h',
            color_discrete_sequence=['#0072BD'],text='mae_increase_mm',
            labels={'input':'Process parameter','mae_increase_mm':'Increase in training MAE (mm)'})
        fig.update_yaxes(categoryorder='array',categoryarray=imp.input.tolist(),autorange='reversed')
        fig.update_xaxes(tickformat='.3f')
        fig.update_traces(error_x=dict(color='#000000',thickness=1),textfont_color='#000000',
            insidetextfont_color='#000000',outsidetextfont_color='#000000',
            texttemplate='%{x:.3f}',textposition='inside',insidetextanchor='start',hovertemplate='%{y}<br>%{x:.3f} mm<extra></extra>')
        plot(style(fig,None,350),'importance')
        st.caption('Training data · 20 permutations')
    else:
        st.subheader('Correlation matrix')
        plot(correlation_figure(df),'correlations')


def dataset_page(df):
    st.markdown('**Dataset**')
    st.text(f'{len(df)} observations | 3 inputs | 3 outputs')
    filtered=df.copy()
    with st.expander('Filter parameter ranges'):
        for col,c in zip(st.columns(3),INPUTS):
            lo,hi=col.slider(INPUT_LABELS[c],float(df[c].min()),float(df[c].max()),(float(df[c].min()),float(df[c].max())),key='filter_'+c)
            filtered=filtered[filtered[c].between(lo,hi)]
    dataset_table(filtered)
    if len(filtered)!=len(df):
        st.caption(f'{len(filtered)} of {len(df)} observations shown.')
    st.download_button('Download CSV',modelling_csv(df),'modelling_dataset.csv','text/csv',key='source_csv',
                       help='All observations and six modelling columns, with full numerical precision.')
    st.caption('Reconstructed reference data; not independently measured experimental results.')
    with st.popover('Data provenance and limitations'):
        provenance=(ROOT/'data/provenance.md').read_text()
        st.markdown(provenance.split('Further scientific qualifications',1)[0].strip())


with st.container(key='shell'):
    st.html('<header class="workspace-header"><h1>L-DED Geometry Predictor</h1><span class="material">Ti-6Al-4V · single track</span></header>')
    st.html('<p class="source-note">Reconstructed, R²-calibrated targets. Not measured geometry or independent experimental validation.</p>')
    try:
        df=load_dataset();metrics,oof,models=training(data_hash());domain=DesignDomain(df)
        init_parameters(df)
    except Exception as exc:
        st.error(f'Cannot initialize project: {exc}');st.stop()
    tabs=st.tabs(['Predictor','Model Evaluation','Process Analysis','Dataset'],key='workspace',on_change='rerun')
    for tab,render in zip(tabs,[lambda:predictor(df,metrics,models,domain),lambda:evaluation_page(df,metrics,oof),lambda:analysis_page(df,models,domain),lambda:dataset_page(df)]):
        if tab.open:
            with tab: render()
