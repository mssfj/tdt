from audit import *
ids=t.randperm(60000,generator=t.Generator().manual_seed(5900)).numpy()[5000:55000]
old=np.random.default_rng([193,0]).choice(ids,5120,replace=False)
remaining=ids[~np.isin(ids,old)]
fresh=np.random.default_rng([194,0]).choice(remaining,7168,replace=False)
safe=np.sort(remaining[~np.isin(remaining,fresh)])
assert len(safe)==len(set(safe))==37712 and not np.isin(safe,old).any() and not np.isin(safe,fresh).any()
np.savetxt('safe.txt',safe,fmt='%d')
digest=sha(Path('safe.txt').read_bytes())
if Path('safe.sha256').exists():assert Path('safe.sha256').read_text().strip()==digest
else:Path('safe.sha256').write_text(digest+'\n')
_,dev,A,Q,C=split()
assert set(np.r_[dev,A,Q,C])<=set(safe)
for name,v in zip(['safe','dev','A','Q','reserved'],[safe,dev,A,Q,C]):
    print(name,len(v),sha(v.astype('<i8').tobytes()))
