"""Presentation helpers; no model or data transformations."""
import pandas as pd
import streamlit as st
from .preprocessing import INPUTS

INPUT_LABELS = {'power_W':'Laser power (W)', 'speed_mm_min':'Scan speed (mm/min)',
                'feed_g_min':'Powder feed rate (g/min)'}
DATASET_COLUMNS = {
 'power_W':'Laser power (W)', 'speed_mm_min':'Scan speed (mm/min)',
 'feed_g_min':'Powder feed rate (g/min)', 'height_synthetic_mm':'Height (mm)',
 'width_synthetic_mm':'Width (mm)', 'depth_synthetic_mm':'Penetration depth (mm)'}

PLOT_CONFIG = {'displaylogo':False, 'scrollZoom':False,
 'modeBarButtonsToRemove':['lasso2d','select2d'],
 'toImageButtonOptions':{'format':'svg','filename':'lded-figure','width':1600,'height':1000,'scale':1}}


def plot(fig, key):
    st.plotly_chart(fig, key=key, width='stretch', theme=None, config=PLOT_CONFIG)


def init_parameters(df):
    if 'parameters' not in st.session_state:
        st.session_state.parameters={c:float(df[c].median()) for c in INPUTS}


def sync_parameter(source, destination, parameter):
    value=st.session_state[source]
    st.session_state[destination]=value
    st.session_state.parameters[parameter]=value


def reset_parameters(defaults):
    st.session_state.parameters=defaults.copy()
    for c,value in defaults.items():
        st.session_state[c+'_number']=value
        st.session_state[c+'_slider']=value


def input_panel(df):
    st.subheader('Process inputs')
    with st.container(key='parameter_grid'):
        for c in INPUTS:
            with st.container(key='parameter_'+c):
                low,high=float(df[c].min()),float(df[c].max())
                nk,sk=c+'_number',c+'_slider'
                if nk not in st.session_state: st.session_state[nk]=st.session_state.parameters[c]
                if sk not in st.session_state: st.session_state[sk]=st.session_state.parameters[c]
                st.number_input(INPUT_LABELS[c],min_value=low,max_value=high,
                    step=.1 if c=='feed_g_min' else 1.,format='%.1f' if c=='feed_g_min' else '%.0f',
                    key=nk,on_change=sync_parameter,args=(nk,sk,c))
                st.slider(INPUT_LABELS[c]+' slider',low,high,step=.1 if c=='feed_g_min' else 1.,key=sk,
                    label_visibility='collapsed',on_change=sync_parameter,args=(sk,nk,c))
                unit={'power_W':'W','speed_mm_min':'mm/min','feed_g_min':'g/min'}[c]
                st.caption(f'{low:g}–{high:g} {unit}')
    defaults={c:float(df[c].median()) for c in INPUTS}
    st.button('Reset inputs',key='reset_inputs',on_click=reset_parameters,args=(defaults,),width='stretch')
    st.caption('Sampled support only. No verified success/failure window.')


def performance_table(table):
    display=table[['model','r2','mae_mm','rmse_mm']].rename(columns={
        'model':'Model','r2':'LOOCV R²','mae_mm':'MAE (mm)','rmse_mm':'RMSE (mm)'})
    def emphasize(column):
        if column.name=='Model': return ['']*len(column)
        best=column.max() if column.name=='LOOCV R²' else column.min()
        return ['background-color: #EDF2F5; font-weight: 600' if value==best else '' for value in column]
    styled=display.style.apply(emphasize).format({'LOOCV R²':'{:.4f}','MAE (mm)':'{:.5f}','RMSE (mm)':'{:.5f}'})
    st.dataframe(styled,hide_index=True,width='stretch',row_height=30,height=250)


def modelling_data(df: pd.DataFrame) -> pd.DataFrame:
    """Select and label the training inputs/targets without rounding values."""
    return df.loc[:,list(DATASET_COLUMNS)].rename(columns=DATASET_COLUMNS).copy()


def modelling_csv(df: pd.DataFrame) -> str:
    return modelling_data(df).to_csv(index=False)


def dataset_table(df, key='source_table'):
    display=modelling_data(df)
    config={label:st.column_config.NumberColumn(label,
        format='%.3f' if source.endswith('_mm') else '%.1f' if source=='feed_g_min' else '%.0f')
        for source,label in DATASET_COLUMNS.items()}
    st.dataframe(display,hide_index=True,width='stretch',height=430,row_height=28,
                 column_config=config,key=key)
