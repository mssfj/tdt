"""Read-only cost controls. No credentials or contract operations."""
import time,os,json,math,shutil,signal,subprocess
from pathlib import Path
INITIAL=48*3600
def need(ok,why):
    if not ok:raise RuntimeError('INCONCLUSIVE / HOLD: '+why)
def limits(cfg):
    start,rate,fixed,balance=[float(cfg[k]) for k in ['start_unix','all_in_usd_per_hour','fixed_usd','available_usd']]
    need(all(map(math.isfinite,[start,rate,fixed,balance])) and 0<rate and 0<=fixed and balance>=0 and type(cfg.get("auto_topup_verified")) is bool,'price or balance')
    need(cfg['disk_gb']==150 and cfg['browser_interval_minutes']==30 and cfg['backup_ready'] is True,'storage/monitor')
    return start+min(INITIAL,funded(cfg))
def funded(cfg):
    if cfg['auto_topup_verified'] is True:return math.inf
    return (cfg['available_usd']-cfg['fixed_usd'])*3600/cfg['all_in_usd_per_hour']
def schedule(start,now,worst,done,cfg):
    need(type(done) is int and 0<=done<=24 and 0<worst<math.inf and now>=start,'schedule')
    work=(24-done)*1.10*worst
    required=work+cfg['diagnostic_seconds']+cfg['transfer_delete_seconds']
    credit=funded(cfg)
    need(now-start+required<credit,'insufficient verified credit')
    deadline=min(start+credit,now+required+max(3600,work*.10))
    return dict(done=done,utc=now,worst=worst,required=required,deadline=deadline,
                projected_usd=cfg['fixed_usd']+cfg['all_in_usd_per_hour']*(now-start+required)/3600)

def blind(elapsed,wall,diag,transfer):
    # 16 N R0 prefix only. No observations of training performance.
    need(0<wall<=elapsed and diag>=1800 and transfer>=3000,'forecast arguments')
    W=wall*120/16
    cal=elapsed-wall+W+300
    total=estimate(W,W,cal,diag,transfer)
    return dict(N=16,elapsed=elapsed,wall=wall,projected_wall=W,calibration=cal,total=total,
                advisory_only=True)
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
        self.drain=self.end-max(3000.,float(self.cfg['transfer_delete_seconds']))
        self.phase='calibration'
        self.origin=time.monotonic()-(time.time()-self.start)
        self.deadline=min(self.start+7200,self.drain)
        self.until=self.origin+(self.deadline-self.start)
        self.last=0
        self.pulse=0
        self.check()
    def check(self,extra=0):
        now=time.time()
        need(now+extra<self.deadline and time.monotonic()+extra<self.until,'deadline')
        if 0<=now-self.last<1:return
        self.last=now
        need(not (self.out/'STOP').exists() and not (self.out/'STOP_NOW').exists(),'stop requested')
        need(shutil.disk_usage(self.out).free>8*10**9,'free space')
        path=self.out/'watchdog.log'
        need(now-path.stat().st_mtime<90,'watchdog stale')
        with path.open() as f:armed=json.loads(f.readline())
        need(armed['event']=='armed' and str(armed['instance'])==self.instance and abs(armed['stop_utc']-(self.end-2400))<1.01,'watchdog deadline')
        os.kill(int(armed['pid']),0)
        need(armed['verified'] is True and armed['start']==self.start,'host verification')
        need(os.getsid(armed['pid'])==armed['pid']!=os.getsid(0),'independent session')
        if (self.out/'started').exists() and time.monotonic()-self.pulse>=15:
            (self.out/'worker.live').touch()
            self.pulse=time.monotonic()
    def schedule(self,done,worst):
        self.check()
        record=schedule(self.start,max(time.time(),self.start+time.monotonic()-self.origin),worst,done,self.cfg)
        file=self.out/f'budget-{done:02}.json'
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,allow_nan=False))
        tmp.replace(file)
        print('operational forecast',record,flush=True)
        self.drain=record['deadline']-self.cfg['transfer_delete_seconds']
        self.phase='main'
        self.deadline=self.drain
        self.until=self.origin+(self.deadline-self.start)
        self.last=0
        self.check(record['required']-self.cfg['transfer_delete_seconds'])
        return record['required']-self.cfg['transfer_delete_seconds']
    def early(self,wall):
        self.check()
        return blind(max(time.time()-self.start,time.monotonic()-self.origin),wall,self.diag,self.cfg['transfer_delete_seconds'])
    def release(self,C,wall_cal):
        self.check()
        need(C>0 and self.cfg['transfer_delete_seconds']>=3000,'reserve')
        return self.schedule(0,max(C,wall_cal))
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
