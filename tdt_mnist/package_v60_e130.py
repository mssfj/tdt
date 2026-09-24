"""Archive the retrospective review and frozen evidence."""
import hashlib,json,shutil,zipfile
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parent;R=H/'results/e130-v60-20260924'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 audit=json.loads((R/'INTEGRITY_AUDIT.json').read_text());assert audit['passed'] and audit['independent_extraction_audit']
 report=B/'doc/TDT-v6.0_E130_過去選抜の再点検.md';shutil.copy2(report,R/'README.md');s=R/'sources';s.mkdir(exist_ok=True)
 for n in ['review_v60_e130.py','audit_v60_e130.py','package_v60_e130.py']:shutil.copy2(H/n,s/n)
 (R/'FINAL_STATUS.json').write_text(json.dumps(dict(status='complete',kind='retrospective_review',new_training=0,new_model_evaluations=0,test_evaluations=0,prior_decisions_changed=False,confirmed_missed_effective_long_run=False,reconsideration_candidates=['E80','E62','E66','E104','E95','E123-rms','E108','E118']),indent=2)+'\n')
 files=sorted(p for p in R.rglob('*') if p.is_file() and p!=R/'archive_manifest.json')+[report];manifest={str(p.relative_to(B)):sha(p) for p in files};(R/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(R/'archive_manifest.json')
 archive=B/'doc/TDT-v6.0_E130_再点検データ.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(B))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n');print('Archive CRC and all SHA256 verified')
if __name__=='__main__':main()
