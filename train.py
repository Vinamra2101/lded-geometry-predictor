"""Rebuild numeric results and standalone interactive HTML figures."""
import plotly.express as px
from src.preprocessing import ROOT, load_dataset, INPUTS, TARGETS
from src.evaluation import evaluate, save_results
from src.prediction import DesignDomain, best_rows, predict_checked
from src.visualization import (metric_bars, diagnostics, response_figures, sensitivity_figure,
                               correlation_figure, cross_section, style)
from src.analysis import importance_table, shap_values
from src.reporting import update_readme


def main():
    df=load_dataset();domain=DesignDomain(df)
    metrics,predictions,models=evaluate(df,progress=lambda message: print(message,flush=True))
    save_results(metrics,predictions)
    update_readme(metrics)
    directory=ROOT/'results'/'figures';directory.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.write_html(directory/(name+'.html'),include_plotlyjs='directory',config={'displaylogo':False,'toImageButtonOptions':{'format':'svg','width':1600,'height':1000}})
    point=df[INPUTS].median().to_numpy()
    geometry={}
    for _,row in best_rows(metrics).iterrows():
        geometry[row.output]=predict_checked(models[(row.approach,row.output,row.model)],[point],domain)[0]
    save(cross_section(geometry['Height'],geometry['Width'],geometry['Penetration']),'cross_section')
    for output in TARGETS:
        for metric in ['r2','mae_mm','rmse_mm']:
            save(metric_bars(metrics,output,metric),f'{output}_{metric}')
        for approach in ['A','B']:
            p,r=diagnostics(predictions,output,approach)
            save(p,f'{output}_{approach}_parity');save(r,f'{output}_{approach}_residual')
            model=models[(approach,output,'GPR')]
            s,c=response_figures(df,model,domain,output,INPUTS[0],INPUTS[1],point[2])
            save(s,f'{output}_{approach}_surface');save(c,f'{output}_{approach}_contour')
            save(sensitivity_figure(df,model,domain,INPUTS[0],point,True),f'{output}_{approach}_uncertainty')
            imp=importance_table(model,df,output)
            save(style(px.bar(imp,x='input',y='mae_increase_mm',error_y='std_mm'),'Training permutation importance'),f'{output}_{approach}_importance')
            values,base=shap_values(model,df,point)
            save(style(px.bar(values,x='input',y='contribution_mm'),f'SHAP · baseline {base:.4f} mm'),f'{output}_{approach}_shap')
    save(correlation_figure(df),'correlation')
    print(best_rows(metrics).to_string(index=False),flush=True)

if __name__=='__main__': main()
