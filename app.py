"""Scientific workspace. Run: streamlit run app.py."""
import plotly.express as px
import streamlit as st
from src.preprocessing import load_dataset, INPUTS, TARGETS, data_hash, DATA_PATH, ROOT
from src.models import MODEL_NAMES
from src.evaluation import evaluate
from src.prediction import DesignDomain, best_rows, predict_checked
from src.visualization import (cross_section, metric_bars, diagnostics, response_figures,
                               sensitivity_figure, correlation_figure, style)
from src.analysis import importance_table, shap_values
from src.ui import (INPUT_LABELS, COLUMN_LABELS, plot, init_parameters, input_panel, performance_table, dataset_table)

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
            st.error('Outside sampled support. Prediction blocked; select a supported input combination.')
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
                    st.metric(('Penetration' if output=='Penetration' else output)+' (mm)',f'{value:.4f}' if value is not None else '—')
                    st.caption(f'{row.model} · {row.approach}')
        if len(result)==3:
            plot(cross_section(result['Height'],result['Width'],result['Penetration']),'cross')
        st.caption('Schematic cross-section · equal horizontal/vertical mm scale · elliptical profile assumed.')
        with st.expander('Selected-model LOOCV summary',expanded=True):
            summary=winners[['output','model','approach','r2','mae_mm','rmse_mm']].copy()
            summary['output']=summary.output.map({k:i for i,k in enumerate(TARGETS)})
            summary=summary.sort_values('output');summary['output']=list(TARGETS)
            summary=summary.rename(columns={'output':'Output','model':'Model','approach':'Features','r2':'R²','mae_mm':'MAE (mm)','rmse_mm':'RMSE (mm)'})
            st.dataframe(summary.style.format({'R²':'{:.4f}','MAE (mm)':'{:.5f}','RMSE (mm)':'{:.5f}'}),hide_index=True,width='stretch',row_height=28,height=125)
            st.caption('A: original inputs · B: engineered descriptor. Lowest LOOCV RMSE selects each model; selection scores may be optimistic.')


def evaluation_page(df,metrics,oof):
    a,b,c=st.columns([1,1,1.4])
    output=a.selectbox('Output',list(TARGETS),key='performance_output')
    approach=b.selectbox('Features',['A','B'],format_func=lambda x:'Original inputs (A)' if x=='A' else 'Engineered feature (B)',key='performance_approach')
    name=c.selectbox('Diagnostic model',MODEL_NAMES,key='diagnostic_model')
    st.subheader('Leave-one-out model comparison')
    table=metrics[(metrics.output==output)&(metrics.approach==approach)].sort_values('rmse_mm')
    performance_table(table)
    st.caption(f'{len(df)} held-out predictions per model · shaded cells mark best values · errors in mm.')
    view=st.radio('Evaluation view',['Parity & residuals','Feature comparison'],horizontal=True,key='evaluation_view',label_visibility='collapsed')
    if view=='Parity & residuals':
        p,r=diagnostics(oof,output,approach,name)
        a,b=st.columns(2)
        with a: st.subheader('Parity');plot(p,'parity')
        with b: st.subheader('Residuals');plot(r,'residual')
        st.caption(f'{name} · {output.lower()} · reference = supplied synthetic target. Residual = reference − LOOCV prediction.')
    else:
        metric=st.selectbox('Comparison metric',['r2','mae_mm','rmse_mm'],format_func={'r2':'R²','mae_mm':'MAE (mm)','rmse_mm':'RMSE (mm)'}.get,key='comparison_metric')
        plot(metric_bars(metrics,output,metric),'feature_comparison')
        st.caption('Solid: original inputs (A) · hatched: engineered descriptor (B).')
    st.download_button('Export metrics CSV',metrics.to_csv(index=False),'model_metrics.csv','text/csv',key='metrics_csv')


def analysis_page(df,models,domain):
    a,b,c=st.columns(3)
    output=a.selectbox('Output',list(TARGETS),key='surface_output')
    uncertainty_selected=st.session_state.get('analysis_section')=='GPR uncertainty'
    name=b.selectbox('Model',['GPR'] if uncertainty_selected else MODEL_NAMES,index=0 if uncertainty_selected else 4,key='surface_model',disabled=uncertainty_selected)
    approach=c.selectbox('Features',['A','B'],format_func=lambda x:'Original inputs (A)' if x=='A' else 'Engineered feature (B)',key='surface_approach')
    model=models[(approach,output,name)]
    section=st.radio('Analysis',['Response & contour','Sensitivity','GPR uncertainty','Importance','SHAP','Correlation'],horizontal=True,key='analysis_section',label_visibility='collapsed')
    point=[st.session_state.parameters[c] for c in INPUTS]
    if section=='Response & contour':
        a,b,c=st.columns(3)
        x_name=a.selectbox('X-axis',INPUTS,format_func=INPUT_LABELS.get,key='surface_x')
        y_name=b.selectbox('Y-axis',[v for v in INPUTS if v!=x_name],format_func=INPUT_LABELS.get,key='surface_y')
        fixed=next(v for v in INPUTS if v not in [x_name,y_name])
        fixed_value=c.slider('Fixed '+INPUT_LABELS[fixed],float(df[fixed].min()),float(df[fixed].max()),float(df[fixed].median()),key='fixed_'+fixed)
        surface,contour=response_figures(df,model,domain,output,x_name,y_name,fixed_value)
        a,b=st.columns(2)
        with a: st.subheader('Response surface');plot(surface,'surface')
        with b: st.subheader('Contour');plot(contour,'contour')
        st.caption('3D markers: all reference rows; their fixed parameter may differ from the slice. Contour markers: rows on this slice. Unsupported or nonpositive predictions are blank.')
    elif section in ['Sensitivity','GPR uncertainty']:
        axis=st.selectbox('Varying input',INPUTS,format_func=INPUT_LABELS.get,key='sensitivity_axis')
        uncertainty=section=='GPR uncertainty'
        if uncertainty:
            model=models[(approach,output,'GPR')]
        plot(sensitivity_figure(df,model,domain,axis,point,uncertainty),'sensitivity')
        fixed_text=' · '.join(f'{INPUT_LABELS[c]} = {point[INPUTS.index(c)]:g}' for c in INPUTS if c!=axis)
        st.caption('Fixed: '+fixed_text+'. Set the baseline in Predictor.')
        if uncertainty:
            st.caption('±1.96 predictive σ in mm, including assumed kernel noise. Model-conditional uncertainty; experimental coverage is unverified.')
    elif section=='Importance':
        imp=importance_table(model,df,output)
        imp['input']=imp.input.map(INPUT_LABELS)
        fig=px.bar(imp,x='mae_increase_mm',y='input',error_x='std_mm',orientation='h',color_discrete_sequence=['#245C83'],labels={'input':'Input','mae_increase_mm':'Increase in training MAE (mm)'})
        plot(style(fig,None,350),'importance')
        st.caption('Training-fit permutation importance · 20 shuffles. Exploratory, not validation or causal effect; shuffles may leave sampled support.')
    elif section=='SHAP':
        if not domain.contains([point])[0]:
            st.error('Select supported inputs in Predictor before explaining the prediction.')
        else:
            values,base=shap_values(model,df,point)
            values['input']=values.input.map(INPUT_LABELS)
            fig=px.bar(values,x='contribution_mm',y='input',orientation='h',color_discrete_sequence=['#245C83'],labels={'input':'Input','contribution_mm':'Contribution to prediction (mm)'})
            plot(style(fig,None,350),'shap_plot')
            st.caption(f'Baseline {base:.4f} mm + contributions = {base+values.contribution_mm.sum():.4f} mm. Predictor inputs define this point.')
            st.caption('Exact interventional SHAP · all 32 source rows as background. Masked combinations may leave sampled support; not causal attribution.')
    else:
        plot(correlation_figure(df),'correlations')
        st.caption('Pearson correlation across supplied inputs and reconstructed geometry.')
    st.caption('Figure toolbar: SVG export at 1600 × 1000. Surfaces are rasterized within SVG; 2D plots retain vector lines/text.')


def dataset_page(df):
    st.caption(f'{len(df)} source rows · {int(df.isna().sum().sum())} missing cells · {int(df.provenance.str.contains('imputed').sum())} rows with imputed width/depth · reconstructed targets')
    a,b=st.columns(2)
    view=a.selectbox('Columns',['Geometry and inputs','All source columns'],key='dataset_view')
    provenance=b.selectbox('Source assignment',['All rows','Imputed outputs','Provisional graph assignment'],key='dataset_provenance')
    filtered=df.copy()
    with st.expander('Filter parameter ranges'):
        for col,c in zip(st.columns(3),INPUTS):
            lo,hi=col.slider(INPUT_LABELS[c],float(df[c].min()),float(df[c].max()),(float(df[c].min()),float(df[c].max())),key='filter_'+c)
            filtered=filtered[filtered[c].between(lo,hi)]
    if provenance=='Imputed outputs': filtered=filtered[filtered.provenance.str.contains('imputed')]
    elif provenance=='Provisional graph assignment': filtered=filtered[filtered.provenance.str.contains('provisional')]
    columns=['original_row']+INPUTS+list(TARGETS.values()) if view=='Geometry and inputs' else list(df.columns)
    dataset_table(filtered[columns])
    st.caption(f'{len(filtered)} of {len(df)} rows shown. Sort by column headers. Full-precision values are retained in the exported source CSV.')
    st.caption(' · '.join(f'{INPUT_LABELS[c]}: {df[c].min():g}–{df[c].max():g}' for c in INPUTS)+'.')
    st.download_button('Export unchanged source CSV',DATA_PATH.read_bytes(),'nabhani_synthetic_reconstruction.csv','text/csv',key='source_csv')
    with st.expander('Ranges, statistics and missing values'):
        st.dataframe(df.describe().T.rename(index=COLUMN_LABELS).style.format('{:.5f}'),width='stretch')
        st.dataframe(df.isna().sum().rename('Missing cells').to_frame(),width='stretch')
        st.caption('Height: height_synthetic_mm · width: width_synthetic_mm · penetration: depth_synthetic_mm. Initial columns are retained, not used as predictors.')
        st.code('SHA-256 '+data_hash(),language=None)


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
