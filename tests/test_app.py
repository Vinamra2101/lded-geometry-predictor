"""Check redesigned controls, lazy sections and numerics against model APIs."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src.preprocessing import ROOT, INPUTS, TARGETS, load_dataset
from src.prediction import best_rows
from src.models import make_model


def navigate(app,label):
    app.session_state['workspace']=label
    app.run()
    assert not app.exception


def test_interactive_dashboard():
    df=load_dataset()
    winners=best_rows(pd.read_csv(ROOT/'results/model_metrics.csv'))
    fitted={r.output:make_model(r.model,r.approach,r.output).fit(df[INPUTS].to_numpy(),df[TARGETS[r.output]]) for _,r in winners.iterrows()}
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=180).run()
    assert not app.exception
    assert [t.label for t in app.tabs]==['Predictor','Model Evaluation','Process Analysis','Dataset']
    assert len(app.get('plotly_chart'))==1
    for values in [(150.,120.,24.),(300.,240.,36.),(225.,180.,30.)]:
        for c,value in zip(INPUTS,values): app.number_input(key=c+'_number').set_value(value)
        app.run();assert not app.exception
        for c,value in zip(INPUTS,values): assert app.slider(key=c+'_slider').value==pytest.approx(value)
        for output,metric in zip(TARGETS,app.metric):
            assert metric.value==f'{fitted[output].predict([values])[0]:.4f}'
    app.slider(key='power_W_slider').set_value(275.).run()
    assert app.number_input(key='power_W_number').value==275.
    for c,value in zip(INPUTS,(150.,240.,24.)): app.number_input(key=c+'_number').set_value(value)
    app.run()
    assert all(m.value=='—' for m in app.metric)
    assert any('blocked' in e.value.lower() for e in app.error)
    app.button(key='reset_inputs').click().run()
    assert all(app.number_input(key=c+'_number').value==df[c].median() for c in INPUTS)
    navigate(app,'Model Evaluation')
    assert len(app.dataframe[0].value)==6
    for i,name in enumerate(['Linear Regression','Polynomial Regression','Random Forest','SVR','GPR','XGBoost']):
        app.selectbox(key='diagnostic_model').set_value(name)
        app.selectbox(key='performance_output').set_value(list(TARGETS)[i%3])
        app.selectbox(key='performance_approach').set_value('A' if i%2 else 'B').run()
        assert not app.exception and len(app.get('plotly_chart'))==2
    app.radio(key='evaluation_view').set_value('Feature comparison').run()
    for metric in ['r2','mae_mm','rmse_mm']:
        app.selectbox(key='comparison_metric').set_value(metric).run()
        assert not app.exception and len(app.get('plotly_chart'))==1
    navigate(app,'Process Analysis')
    for c in INPUTS:
        app.selectbox(key='surface_x').set_value(c).run()
        assert not app.exception and len(app.get('plotly_chart'))==2
    for output in TARGETS:
        app.selectbox(key='surface_output').set_value(output).run()
        assert not app.exception
    app.selectbox(key='surface_model').set_value('Random Forest').run()
    app.selectbox(key='surface_approach').set_value('B').run()
    for section in ['Sensitivity','GPR uncertainty','Importance','SHAP','Correlation']:
        app.radio(key='analysis_section').set_value(section).run()
        assert not app.exception and len(app.get('plotly_chart'))==1
        if section in ['Sensitivity','GPR uncertainty']:
            for c in INPUTS:
                app.selectbox(key='sensitivity_axis').set_value(c).run();assert not app.exception
    navigate(app,'Dataset')
    app.selectbox(key='dataset_view').set_value('All source columns').run()
    assert len(app.dataframe[0].value)==32
    app.selectbox(key='dataset_provenance').set_value('Imputed outputs').run()
    assert len(app.dataframe[0].value)==2
    app.selectbox(key='dataset_provenance').set_value('Provisional graph assignment').run()
    assert len(app.dataframe[0].value)==30
    app.selectbox(key='dataset_provenance').set_value('All rows').run()
    app.slider(key='filter_power_W').set_value((250.,300.)).run()
    assert len(app.dataframe[0].value)==18
    navigate(app,'Predictor')
    assert all(app.number_input(key=c+'_number').value==df[c].median() for c in INPUTS)
