import time
from pathlib import Path
import pandas as pd

def analyze_csv(path: str, question: str='Analyze this CSV'):
    started=time.perf_counter(); df=pd.read_csv(path)
    numeric=df.select_dtypes(include='number')
    output={"file":Path(path).name,"rows":int(len(df)),"columns":list(df.columns),"missing_values":{k:int(v) for k,v in df.isna().sum().items()},"numeric_summary":numeric.describe().round(3).to_dict() if not numeric.empty else {},"sample":df.head(5).where(pd.notna(df),None).to_dict(orient='records'),"request":question}
    return {"tool":"csv_analysis","success":len(df)>0,"output":output,"execution_time":time.perf_counter()-started,"execution_cost":0.0}
