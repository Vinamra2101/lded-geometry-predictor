"""Presentation helpers; no model or data transformations."""
import pandas as pd
import streamlit as st
from .preprocessing import INPUTS

INPUT_LABELS = {'power_W':'Laser power (W)', 'speed_mm_min':'Scan speed (mm/min)',
                'feed_g_min':'Powder feed rate (g/min)'}
PREDICTOR_DEFAULTS = {'power_W':250., 'speed_mm_min':180., 'feed_g_min':30.}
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
        st.session_state.parameters=PREDICTOR_DEFAULTS.copy()


def sync_parameter(parameter):
    st.session_state.parameters[parameter]=st.session_state[parameter+'_number']


def reset_parameters():
    st.session_state.parameters=PREDICTOR_DEFAULTS.copy()
    for c,value in PREDICTOR_DEFAULTS.items():
        st.session_state[c+'_number']=value


def input_panel(df):
    st.subheader('Process parameters')
    with st.container(key='parameter_grid'):
        for c in INPUTS:
            with st.container(key='parameter_'+c):
                low,high=float(df[c].min()),float(df[c].max())
                key=c+'_number'
                if key not in st.session_state:
                    st.session_state[key]=st.session_state.parameters.get(c,PREDICTOR_DEFAULTS[c])
                st.number_input(INPUT_LABELS[c],min_value=low,max_value=high,
                    step=.1 if c=='feed_g_min' else 1.,format='%.1f' if c=='feed_g_min' else '%.0f',
                    key=key,on_change=sync_parameter,args=(c,))
    st.button('Reset',key='reset_inputs',on_click=reset_parameters,width='stretch')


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
