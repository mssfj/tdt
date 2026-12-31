"""Read-only cost controls. No credentials or contract operations."""
import time,os,json,math,shutil,signal,subprocess
from pathlib import Path
def need(ok,why):
    if not ok:raise RuntimeError('INCONCLUSIVE / HOLD: '+why)
def limits(cfg):
    start,rate,fixed,balance=[float(cfg[k]) for k in ['start_unix','all_in_usd_per_hour','fixed_usd','available_usd']]
    need(all(map(math.isfinite,[start,rate,fixed,balance])) and 0<rate and 0<=fixed<5 and balance>=5,'price or balance')
    need(cfg['disk_gb']==150 and cfg['external_stop_ready'] is True and cfg['backup_ready'] is True,'storage/monitor')
    return start+min(30*3600,(5-fixed)*3600/rate)
def hardware(name,driver,cuda,disk):
    need(name in ('NVIDIA GeForce RTX 5060','NVIDIA GeForce RTX 5060 Ti'),'GPU model')
    need(tuple(map(int,driver.split('.')))>=(580,65,6) and int(cuda.split('.')[0])>=13,'CUDA or driver')
    need(disk>=150000000000,'disk')
def estimate(C,wall_cal,elapsed,overhead,transfer,tail=0):
    # No unmeasured prefix savings. Charge all 24 C and a further 10% execution margin.
    return elapsed+24*(C+max(wall_cal-C,0))*1.10+overhead+transfer+tail
class Guard:
    def __init__(self,out):
        self.out=out
        self.cfg=json.loads((out/'rental.json').read_bytes())
        from preflight import check
        check(self.cfg)
        self.diag=float(self.cfg['diagnostic_seconds'])
        self.end=limits(self.cfg)
        self.start=float(self.cfg['start_unix'])
        self.instance=os.environ.get('CONTAINER_ID','')
        need(self.instance.isdigit() and self.instance==str(self.cfg['instance']),'instance mismatch')
        need(self.start<=time.time(),'clock')
        self.drain=self.end-max(2400.,float(self.cfg['transfer_delete_seconds']))
        self.phase='calibration'
        self.deadline=min(self.start+7200,self.drain)
        self.until=time.monotonic()+self.deadline-time.time()
        self.last=0
        self.check()
    def check(self,extra=0):
        now=time.time()
        need(now+extra<self.deadline and time.monotonic()+extra<self.until,'deadline')
        if now-self.last<1:return
        self.last=now
        need(not (self.out/'STOP').exists(),'stop requested')
        need(shutil.disk_usage(self.out).free>8*10**9,'free space')
        path=self.out/'watchdog.log'
        need(now-path.stat().st_mtime<90,'watchdog stale')
        with path.open() as f:armed=json.loads(f.readline())
        need(armed['event']=='armed' and str(armed['instance'])==self.instance and abs(armed['stop_utc']-(self.end-1200))<1.01,'watchdog deadline')
        os.kill(int(armed['pid']),0)
        a=json.loads((self.out/'external.json').read_bytes())
        need(str(a['instance'])==self.instance and 0<=now-a['utc']<=90 and a['ok'] is True,'external monitor')
        need(0<=a['spent_usd']<5 and a['upper_total_usd']<=5 and a['upper_total_usd']>=a['spent_usd'] and a['balance_usd']>=a['upper_total_usd']-a['spent_usd'],'billing')
        need(a['deadline']<=self.end+1 and a['deadline']>=self.drain,'external deadline')
        self.deadline=min(self.deadline,a['deadline']-max(2400.,float(self.cfg['transfer_delete_seconds'])))
    def release(self,C,wall_cal):
        self.check()
        need(C>0 and self.cfg['transfer_delete_seconds']>=2400,'reserve')
        extra=estimate(C,wall_cal,0,self.diag,0)
        need(time.time()+extra<self.drain,'projected campaign exceeds budget')
        self.phase='main'
        self.deadline=self.drain
        self.until=time.monotonic()+self.deadline-time.time()
        self.last=0
        self.check(extra)
        return extra
def machine(out):
    import torch,numpy as np
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,'one CUDA device')
    name=torch.cuda.get_device_name()
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    hardware(name,driver,torch.version.cuda,shutil.disk_usage(out).total)
    need(torch.backends.cuda.matmul.fp32_precision=='ieee' and torch.backends.cudnn.conv.fp32_precision=='ieee','math mode')
    cv=subprocess.check_output(['codex','--version'],text=True).strip()
    need(subprocess.run(['codex','login','status'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0,'Codex authentication')
    return dict(name=name,driver=driver,torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,codex=cv)

