from pathlib import Path
import json,sys,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
from combined_portfolio import DEFAULT,plans
out=ROOT/'outputs/portfolio';out.mkdir(exist_ok=True)
raw=pd.read_csv(ROOT/'outputs/intervention_upgrade/roof_tradeoffs_SIMULATED.csv',dtype={'building_id':str}).sort_values(['building_id','roof_albedo'])
_,p=plans(raw);(out/'screening_default.json').write_text(json.dumps({'config':DEFAULT,'plans':p},indent=2))
joint=json.loads((out/'joint_default.json').read_text()) if (out/'joint_default.json').exists() else {}
ai=json.loads((ROOT/'outputs/intervention_upgrade/hybrid_report.json').read_text())['mean_scene_mae_Wm2']
comparison=ROOT/'outputs/rubric_evidence/ai_model_comparison.json'
comparison=json.loads(comparison.read_text()) if comparison.exists() else {}
html=(ROOT/'portfolio_template.html').read_text();
for key,v in [('DATA',raw.to_dict('records')),('DEFAULT',DEFAULT),('JOINT',joint),('AI',ai),('MODEL_COMPARISON',comparison)]:html=html.replace('__'+key+'__',json.dumps(v,allow_nan=False))
(out/'Decision_Studio_OFFLINE.html').write_text(html)
