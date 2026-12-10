import sys
from pathlib import Path
root=Path(__file__).resolve().parents[4]
judge_dir=root/'work/code/t2_gpu_judge'
sys.path.insert(0,str(judge_dir))
import score_t2_gpu as judge
contract=root/'work/results/t2_hsl_finetune/contract/HSL-FT-PILOT'
errs=judge.check_contract_dir(contract)
if errs: raise SystemExit('; '.join(errs))
meta=__import__('json').loads((contract/'contract.json').read_text(encoding='utf-8'))
name=meta['model_id'].upper()
def solo(extra):
    if len(extra)!=1: raise ValueError('expected exactly one contract')
    return [(name,extra[0])],[name]
judge.collect_pool_and_added=solo
out=root/'work/results/t2_hsl_finetune/scores_solo'
result=judge.run_judge([contract],baseline=False,out_dir=out,device_req='cuda',workers=4,rounds=1000,batch_size=25)
print(__import__('json').dumps(result,indent=2))
