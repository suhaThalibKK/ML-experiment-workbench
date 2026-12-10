"""Refresh the workbench model and output data from its bundled programs."""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from reference_runs import DATASETS, export_run
from sync_experiment_07 import sync as sync_experiment_07

ASSETS = Path(__file__).resolve().parents[1] / "dist" / "assets"

def serial(obj):
 if isinstance(obj,(np.ndarray,pd.Index)): return obj.tolist()
 if isinstance(obj,np.generic): return obj.item()
 if isinstance(obj,Path): return str(obj)
 raise TypeError(type(obj))

def export_naive_bayes(assets):
 program=assets/'02_naive_bayes.py'
 spec=importlib.util.spec_from_file_location('reference_exp2',program)
 module=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=module
 spec.loader.exec_module(module)
 path=assets/'naiv.csv'
 frame=pd.read_csv(path)
 with contextlib.redirect_stdout(io.StringIO()) as stdout:
  model,X_test,y_test,predictions=module.main(path)
 train,test=module.split_rows(len(frame))
 correct=int(np.sum(y_test==predictions))
 experiment={
  'description':'Classify records in naiv.csv from glucose and blood pressure using Gaussian Naive Bayes.',
  'datasetLabel':f'naiv.csv · {len(frame):,} records',
  'split':f'{len(train)} train · {len(test)} test',
  'metrics':[
   {'label':'Test accuracy','value':f'{correct/len(test):.2%}','note':f'{correct} of {len(test)} test records'},
   {'label':'Features','value':'2','note':'Glucose and blood pressure'},
   {'label':'Shuffle seed','value':'42','note':'Same split as the lab record'},
  ],
  'source':program.read_text(),'output':stdout.getvalue(),'datasets':['naiv'],'uploadDatasets':['naiv'],
  'uploadHelp':'Upload naiv.csv with glucose and bloodpressure as inputs and diabetes (0 or 1) as the target.',
 }
 data={'columns':list(frame.columns),'rows':frame.values.tolist(),'count':len(frame)}
 fitted={
  'classes':model.classes_,'means':model.means_,'variances':model.variances_,
  'logPriors':model.log_priors_,'features':module.FEATURES,'defaults':X_test[0],
  'trainCount':len(train),'testRows':test,'predictions':predictions,'correct':correct,
  'matrix':confusion_matrix(y_test,predictions,labels=model.classes_),
 }
 return experiment,data,fitted

def refresh(assets=ASSETS):
 path=assets/'lab-data.json'
 pack=json.loads(path.read_text())
 for experiment in pack['experiments']:
  number=experiment['id']
  if number==2:
   updates,pack['datasets']['naiv'],pack['models']['gaussian']=export_naive_bayes(assets)
  elif number in DATASETS:
   updates,key,data,model,fitted,files=export_run(number,assets)
   pack['datasets'][key]=data
   pack['models'][model]=fitted
   for filename in ('heart_evaluation.png','clustering_comparison.png'):
    if filename in files:
     (assets/filename).write_bytes(files[filename])
  else:
   continue
  experiment.update(updates)
 path.write_text(json.dumps(pack,default=serial,ensure_ascii=True,allow_nan=False,separators=(',',':')))
 sync_experiment_07(assets)
 print('Exported eight reference runs and fitted browser models.')


if __name__=='__main__':
 refresh()
