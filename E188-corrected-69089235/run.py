from core import *
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('mode',choices=['cpu','smoke','gpu','pilot','train','ste','freeze','test'])
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
out=args.out.resolve()
out.mkdir(exist_ok=True,parents=True)
if args.mode=='cpu':
    from fixtures import fixtures
    fixtures('cpu',out)
else:
    from stages import dispatch
    dispatch(args.mode,out)
